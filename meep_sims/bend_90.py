"""
90-degree waveguide bend for AdjointDiffusion, in the same style as the splitter and coupler files.

Entry points:

    make_sampler_sim(cfg)   -> function with the sampler's signature, returns (fom, gradient)
    evaluate(design, cfg)   -> dict with transmission, reflection, TE1 content and loss per wavelength
    get_fields(design, cfg) -> dict with the field at the center wavelength, permittivity and coordinates

`design` is an Nx x Ny array (default 64 x 64) in [0, 1], indexed [x, y] (first array axis = Meep x),
0 = cladding, 1 = core. Designs are always stored in the LEFT -> TOP frame: light enters from the left
edge and leaves through the top edge.

The other three routings are the same device mirrored (see orient_design):
    right -> top     = mirror in x  (flip array axis 0)
    left  -> bottom  = mirror in y  (flip array axis 1)
    right -> bottom  = both         (180-degree rotation)
Mirrors in x and y are exact symmetries of Maxwell's equations here, also for anisotropic LN with its
crystal axes along the simulation axes, so all four routings have exactly the same transmission. Set
cfg.route to simulate another routing as a check; the design you pass stays in the left -> top frame.

Optional internal symmetry (cfg.symmetric=True): mirror symmetry about the bend's diagonal (the line
through the corner that swaps the input and output ports), design[i, j] = design[N-1-j, N-1-i].
It halves the free parameters and makes the bend look the same from both ports. It requires a square
design and isotropic materials (the mirror swaps x and y, which anisotropic LN does not allow).
"""

from dataclasses import dataclass, field

import numpy as np
import meep as mp
import meep.adjoint as mpa
import autograd.numpy as npa


# ----------------------------------------------------------------------------- materials

def lithium_niobate(n_e=2.138, n_o=2.211, anisotropic=False):
    """LiNbO3 near 1550 nm. anisotropic=True: x-cut, (sim x, sim y, sim z) -> (n_o, n_e, n_o).
    In a bend the light travels along x and then along y, so it sees different indices in each arm."""
    if anisotropic:
        return mp.Medium(epsilon_diag=mp.Vector3(n_o ** 2, n_e ** 2, n_o ** 2))
    return mp.Medium(index=n_e)


def silicon_nitride():
    return mp.Medium(index=2.0)


def _ln():
    return lithium_niobate()


def _sio2():
    return mp.Medium(index=1.44)


ROUTES = ("left-top", "right-top", "left-bottom", "right-bottom")


# ----------------------------------------------------------------------------- configuration

@dataclass
class Config:
    Nx: int = 64                     # design pixels along x
    Ny: int = 64                     # design pixels along y
    pixel: float = 3 / 64            # design pixel size (um): 3 um region at 64 px
    w: float = 1.0                   # waveguide width (um)
    in_offset: float = 0.0           # y position of the input guide (left -> top frame, um)
    out_offset: float = 0.0          # x position of the output guide (left -> top frame, um)
    pml: float = 2.0                 # PML thickness (um)
    margin: float = 1.5              # space between design region and PML (um)
    resolution: int = 21             # Meep pixels per um
    center_wavelength: float = 1.55  # um
    n_wavelengths: int = 1
    wavelength_spacing: float = 0.01 # um
    core: mp.Medium = field(default_factory=_ln)
    clad: mp.Medium = field(default_factory=_sio2)
    eig_parity: int = mp.EVEN_Z      # TE (in-plane E); mp.ODD_Z for Ez
    beta: float = 50.0               # soft minimum over wavelengths (J = transmission, ~0.5..1)
    route: str = "left-top"          # routing to SIMULATE; designs are always given in the left-top frame
    symmetric: bool = False          # enforce mirror symmetry about the bend diagonal

    def __post_init__(self):
        if self.route not in ROUTES:
            raise ValueError(f"route must be one of {ROUTES}")
        if self.symmetric:
            if self.Nx != self.Ny:
                raise ValueError("symmetric=True needs a square design (Nx == Ny)")
            if not np.isclose(self.in_offset, -self.out_offset):
                raise ValueError("symmetric=True needs out_offset == -in_offset so the ports mirror onto each other")

    @property
    def px(self):
        return 1 / self.resolution

    def snap(self, v):
        return round(v / self.px) * self.px

    @property
    def Dx(self):
        return self.Nx * self.pixel

    @property
    def Dy(self):
        return self.Ny * self.pixel

    @property
    def Sx(self):
        return self.snap(self.Dx + 2 * self.margin + 2 * self.pml)

    @property
    def Sy(self):
        return self.snap(self.Dy + 2 * self.margin + 2 * self.pml)

    # ---- routing signs: input on the left (-1) or right (+1); output on the top (+1) or bottom (-1)
    @property
    def sx_in(self):
        return -1 if self.route.startswith("left") else +1

    @property
    def sy_out(self):
        return +1 if self.route.endswith("top") else -1

    @property
    def y_in(self):                  # input guide position, mirrored with the route
        return self.snap(self.sy_out * self.in_offset)

    @property
    def x_out(self):                 # output guide position, mirrored with the route
        return self.snap(-self.sx_in * self.out_offset)

    @property
    def mon_in_x(self):              # input / reflection monitor
        return self.sx_in * (self.Dx / 2 + 1.0)

    @property
    def src_x(self):                 # source sits behind the input monitor
        return self.sx_in * (self.Dx / 2 + 1.2)

    @property
    def mon_out_y(self):
        return self.sy_out * (self.Dy / 2 + 1.0)

    @property
    def mon_size(self):
        return self.snap(2 * self.w)

    @property
    def wavelengths(self):
        k = np.arange(self.n_wavelengths) - (self.n_wavelengths - 1) / 2
        return self.center_wavelength + k * self.wavelength_spacing

    @property
    def frequencies(self):
        return 1 / self.wavelengths

    @property
    def fcen(self):
        return 1 / self.center_wavelength


# ----------------------------------------------------------------------------- design handling

def orient_design(design_lt, route):
    """Left -> top design -> the mirrored design for `route`. Each flip is its own inverse, so the same
    call maps a gradient from the route's frame back to the left -> top frame."""
    d = np.asarray(design_lt)
    if route.startswith("right"):
        d = np.flip(d, axis=0)
    if route.endswith("bottom"):
        d = np.flip(d, axis=1)
    return d


def diagonal_mirror(a):
    """Mirror about the left -> top bend's diagonal: a[i, j] -> a[N-1-j, N-1-i]."""
    a = np.asarray(a)
    return np.flip(a, axis=(0, 1)).T


def symmetrize(design):
    """Projection onto diagonal-symmetric designs. Apply it to final designs when cfg.symmetric=True,
    since the simulation evaluates symmetrize(design), not the raw sample."""
    d = np.asarray(design, dtype=float)
    return 0.5 * (d + diagonal_mirror(d))


def _prep(design, cfg):
    arr = np.squeeze(np.asarray(design, dtype=float))
    if arr.shape != (cfg.Nx, cfg.Ny):
        if arr.size != cfg.Nx * cfg.Ny:
            raise ValueError(f"design has {arr.size} values, expected {cfg.Nx}x{cfg.Ny}")
        arr = arr.reshape(cfg.Nx, cfg.Ny)
    arr = np.clip(arr, 0.0, 1.0)
    return symmetrize(arr) if cfg.symmetric else arr


def _sim_flat(design, cfg):
    """Left -> top design -> flattened design in the simulated route's frame."""
    return orient_design(_prep(design, cfg), cfg.route).flatten()


def _grad_to_lt(g, cfg):
    """Gradient in the simulated frame (Nx*Ny,) -> gradient on the left -> top design (Nx*Ny,)."""
    g = orient_design(np.asarray(g).reshape(cfg.Nx, cfg.Ny), cfg.route)
    if cfg.symmetric:
        g = symmetrize(g)            # chain rule through the (symmetric, linear) projection
    return g.reshape(-1)


# ----------------------------------------------------------------------------- builders

def _build_sim(cfg):
    dv = mp.MaterialGrid(mp.Vector3(cfg.Nx, cfg.Ny), cfg.clad, cfg.core, grid_type="U_MEAN")  # 0 clad, 1 core
    dr = mpa.DesignRegion(dv, volume=mp.Volume(center=mp.Vector3(), size=mp.Vector3(cfg.Dx, cfg.Dy)))

    Sx, Sy = cfg.Sx, cfg.Sy
    geometry = [
        # input guide: from the cell edge on the input side to the cell center (covered by the design)
        mp.Block(center=mp.Vector3(cfg.sx_in * Sx / 4, cfg.y_in), size=mp.Vector3(Sx / 2, cfg.w), material=cfg.core),
        # output guide: from the cell center to the cell edge on the output side
        mp.Block(center=mp.Vector3(cfg.x_out, cfg.sy_out * Sy / 4), size=mp.Vector3(cfg.w, Sy / 2), material=cfg.core),
        mp.Block(center=dr.center, size=dr.size, material=dv),          # design region on top
    ]

    f = cfg.frequencies
    fwidth = max(0.2 * cfg.fcen, 3 * (f.max() - f.min()))
    src_kwargs = {} if cfg.eig_parity == mp.NO_PARITY else {"eig_parity": cfg.eig_parity}
    sources = [mp.EigenModeSource(
        mp.GaussianSource(cfg.fcen, fwidth=fwidth),
        eig_band=1, eig_kpoint=mp.Vector3(-cfg.sx_in), direction=mp.NO_DIRECTION,   # launched toward the design
        size=mp.Vector3(0, cfg.mon_size), center=mp.Vector3(cfg.src_x, cfg.y_in),
        **src_kwargs,
    )]

    sim = mp.Simulation(
        cell_size=mp.Vector3(Sx, Sy),
        boundary_layers=[mp.PML(cfg.pml)],
        geometry=geometry,
        sources=sources,
        default_material=cfg.clad,
        resolution=cfg.resolution,
    )
    return sim, dv, dr


def _monitors(sim, cfg):
    kw = {} if cfg.eig_parity == mp.NO_PARITY else {"eig_parity": cfg.eig_parity}
    vin = mp.Volume(center=mp.Vector3(cfg.mon_in_x, cfg.y_in), size=mp.Vector3(y=cfg.mon_size))
    vout = mp.Volume(center=mp.Vector3(cfg.x_out, cfg.mon_out_y), size=mp.Vector3(x=cfg.mon_size))
    inward = cfg.sx_in < 0           # light travelling toward the design goes +x if it enters on the left
    outward = cfg.sy_out > 0         # light leaving through the top goes +y
    inp = mpa.EigenmodeCoefficient(sim, vin, mode=1, forward=inward, **kw)
    refl = mpa.EigenmodeCoefficient(sim, vin, mode=1, forward=not inward, **kw)
    out = mpa.EigenmodeCoefficient(sim, vout, mode=1, forward=outward, **kw)
    out2 = mpa.EigenmodeCoefficient(sim, vout, mode=2, forward=outward, **kw)   # TE1 in the output guide
    return inp, out, refl, out2


def _make_opt(sim, objectives, arguments, dr, cfg):
    common = dict(simulation=sim, objective_functions=objectives, objective_arguments=arguments,
                  design_regions=[dr])
    try:
        return mpa.OptimizationProblem(frequencies=list(cfg.frequencies), **common)
    except TypeError:                # older Meep: only equally spaced frequencies
        f = cfg.frequencies
        df = (f.max() - f.min()) if len(f) > 1 else 0
        return mpa.OptimizationProblem(fcen=cfg.fcen, df=df, nf=len(f), **common)


def _build_opt(cfg, with_diagnostics=False):
    sim, dv, dr = _build_sim(cfg)
    inp, out, refl, out2 = _monitors(sim, cfg)

    if not with_diagnostics:
        def J_bend(src, o):          # TE0 transmission into the output guide, per wavelength
            return npa.abs(o) ** 2 / npa.abs(src) ** 2
        return _make_opt(sim, [J_bend], [inp, out], dr, cfg), sim, dv

    def T(src, o, r, o2):
        return npa.abs(o) ** 2 / npa.abs(src) ** 2

    def R(src, o, r, o2):
        return npa.abs(r) ** 2 / npa.abs(src) ** 2

    def T1(src, o, r, o2):
        return npa.abs(o2) ** 2 / npa.abs(src) ** 2

    return _make_opt(sim, [T, R, T1], [inp, out, refl, out2], dr, cfg), sim, dv


def _per_freq(v, nf):
    return np.real(np.ravel(np.asarray(v)))[:nf]


def _soft_min(J, beta):
    """Smooth minimum over wavelengths and its weights (sum to 1, leaning to the worst wavelength)."""
    J = np.asarray(J, dtype=float)
    a = -beta * J
    m = a.max()
    w = np.exp(a - m)
    fom = -(m + np.log(w.mean())) / beta
    return fom, w / w.sum()


# ----------------------------------------------------------------------------- 1) for the sampler

def make_sampler_sim(cfg=None):
    """Returns a function with the signature p_sample expects. It receives the left -> top design and
    returns (fom, gradient). fom = soft minimum over wavelengths of the TE0 transmission (1 = lossless)."""
    cfg = cfg or Config()
    nf = cfg.n_wavelengths

    def bend_sim(struct_np, t, exp_name, prop_dir='top', save_inter=False, interval=1, flag_last=False):
        mp.verbosity(0)
        opt, _, _ = _build_opt(cfg, with_diagnostics=False)
        x = _sim_flat(struct_np, cfg)
        opt.update_design([x])
        f0, g = opt([x])
        J = _per_freq(f0[0] if isinstance(f0, (list, tuple)) else f0, nf)
        g = np.asarray(g, dtype=float)
        if g.ndim == 1:
            g = g[:, None]           # (n_pixels, nf)
        fom, w = _soft_min(J, cfg.beta)
        g_sim = (g[:, :nf] * w[None, :]).sum(axis=1)
        return fom, _grad_to_lt(g_sim, cfg)

    return bend_sim


# ----------------------------------------------------------------------------- 2) standalone metrics

def evaluate(design, cfg=None, verbose=False):
    """Forward run. Per wavelength: TE0 transmission, reflection, TE1 in the output guide, and the rest
    (radiation). Summary values are worst cases over the band."""
    cfg = cfg or Config()
    nf = cfg.n_wavelengths
    mp.verbosity(1 if verbose else 0)
    opt, _, _ = _build_opt(cfg, with_diagnostics=True)
    x = _sim_flat(design, cfg)
    opt.update_design([x])
    try:
        res = opt([x], need_gradient=False)
    except TypeError:
        res = opt([x])
    f0 = res[0] if isinstance(res, tuple) else res
    T, R, T1 = (_per_freq(v, nf) for v in f0)
    fom, _ = _soft_min(T, cfg.beta)
    return {
        "fom": fom,
        "route": cfg.route,
        "wavelengths": cfg.wavelengths,
        "T": T, "R": R, "T_TE1": T1,
        "radiation": 1 - T - R - T1,
        "insertion_loss_db_max": float(np.max(-10 * np.log10(np.maximum(T, 1e-12)))),
        "reflection_db_max": float(np.max(10 * np.log10(np.maximum(R, 1e-12)))),
    }


def check_routes(design, cfg=None):
    """Simulates the same design in all four routings; the transmissions should agree to numerical precision."""
    cfg = cfg or Config()
    out = {}
    for r in ROUTES:
        c = Config(**{**cfg.__dict__, "route": r})
        out[r] = evaluate(design, c)["T"]
    return out


# ----------------------------------------------------------------------------- 3) fields

def get_fields(design, cfg=None, component=None, wavelength=None):
    """One forward run; frequency-domain field at `wavelength` over the whole cell, for cfg.route.
    Monitors are returned as line segments ((x0, y0), (x1, y1)) because the output monitor is horizontal:
        for (x0, y0), (x1, y1) in F["monitor_lines"]: ax.plot([x0, x1], [y0, y1], c="cyan")"""
    cfg = cfg or Config()
    mp.verbosity(0)
    sim, dv, _ = _build_sim(cfg)
    dv.update_weights(_sim_flat(design, cfg))
    fr = 1 / (wavelength or cfg.center_wavelength)

    region = dict(center=mp.Vector3(), size=mp.Vector3(cfg.Sx, cfg.Sy))
    comps = [component] if component is not None else [mp.Ez, mp.Hz]
    dft = sim.add_dft_fields(comps, fr, 0, 1, **region)
    try:
        sim.run(until_after_sources=mp.stop_when_dft_decayed())
    except AttributeError:
        sim.run(until_after_sources=400)

    fields = {c: sim.get_dft_array(dft, c, 0) for c in comps}
    comp = max(fields, key=lambda c: np.abs(fields[c]).max())
    fld = fields[comp]
    eps = sim.get_array(component=mp.Dielectric, **region)
    try:
        xs, ys, _, _ = sim.get_array_metadata(dft_cell=dft)
        xs, ys = np.asarray(xs), np.asarray(ys)
    except Exception:
        xs = np.linspace(-cfg.Sx / 2, cfg.Sx / 2, fld.shape[0])
        ys = np.linspace(-cfg.Sy / 2, cfg.Sy / 2, fld.shape[1])

    h = cfg.mon_size / 2
    xi, yi, xo, yo = cfg.mon_in_x, cfg.y_in, cfg.x_out, cfg.mon_out_y
    return {
        "field": fld,
        "component": "Ez" if comp == mp.Ez else "Hz",
        "intensity": np.abs(fld) ** 2,
        "eps": eps,
        "x": xs,
        "y": ys,
        "extent": [-cfg.Sx / 2, cfg.Sx / 2, -cfg.Sy / 2, cfg.Sy / 2],
        "monitor_lines": [((xi, yi - h), (xi, yi + h)), ((xo - h, yo), (xo + h, yo))],   # input, output
        "design_box": (-cfg.Dx / 2, cfg.Dx / 2, -cfg.Dy / 2, cfg.Dy / 2),
    }
