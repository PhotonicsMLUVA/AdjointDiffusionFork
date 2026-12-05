"""
2x2 coupler (e.g. the 3 dB couplers of an MZI) for AdjointDiffusion, in lithium niobate.

Same three entry points as the 1x2 splitter file:

    make_sampler_sim(cfg)  -> function with the sampler's signature, returns (fom, gradient on the sampler grid)
    evaluate(design, cfg)  -> dict with bar/cross transmission, split ratio, reflection, isolation per wavelength
    get_fields(design, cfg) -> dict with the field at the center wavelength, permittivity and coordinates

`design` is the HALF design: an Nx x Ny_half array (default 64 x 32) in [0, 1], indexed [x, y]
(first array axis = Meep x = propagation, last = Meep y). It is mirrored about y = 0 internally
to build the full Nx x (2*Ny_half) design, so the coupler is exactly symmetric and input 2
behaves as the mirror image of input 1. Gradients are folded back onto the half.
With mirror_design=False, both the design and its gradient use the full grid.
0 = cladding, 1 = core.

Ports (all at x = -/+ edge of the design region):
    input 1  (source) at y = +sep/2      bar   output at y = +sep/2
    input 2           at y = -sep/2      cross output at y = -sep/2

Note on symmetry in the simulation: a single source in input 1 is not mirror-symmetric, so
Meep's mirror symmetry cannot be used directly. The symmetric alternative (exciting both inputs
in phase and in antiphase, each with a mirror plane) needs two half-size simulations, which is
the same total cost as one full simulation, so it is not done here.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import meep as mp
import meep.adjoint as mpa
import autograd.numpy as npa


# ----------------------------------------------------------------------------- materials

def lithium_niobate(n_e=2.138, n_o=2.211, anisotropic=False):
    """LiNbO3 near 1550 nm (bulk indices; for thin-film LN in a 2D model an effective index may be better).

    anisotropic=False: isotropic medium with n_e (the index TE light sees in x-cut LN propagating along
    the crystal y axis).
    anisotropic=True: diagonal permittivity for x-cut LN with propagation along crystal y, mapped to the
    simulation axes as (sim x, sim y, sim z) = (crystal y, crystal z, crystal x) -> (n_o, n_e, n_o).
    Whether MaterialGrid interpolates anisotropic media correctly depends on your Meep version; check
    with a straight-waveguide test before relying on it."""
    if anisotropic:
        return mp.Medium(epsilon_diag=mp.Vector3(n_o ** 2, n_e ** 2, n_o ** 2))
    return mp.Medium(index=n_e)


def _ln():
    return lithium_niobate()


def _sio2():
    return mp.Medium(index=1.44)


# ----------------------------------------------------------------------------- configuration

@dataclass
class Config:
    Nx: int = 64                     # design pixels along propagation
    Ny_half: int = 32                # design pixels in the generated half (full design: 2 * Ny_half)
    pixel: float = 3 / 64            # design pixel size (um): 3 um region at 64 px
    w: float = 1.0                   # waveguide width (um)
    sep: float = 2.0                 # center-to-center spacing of the two guides on each side (um)
    pml: float = 2.0                 # PML thickness (um)
    resolution: int = 21             # Meep pixels per um
    center_wavelength: float = 1.55  # um
    n_wavelengths: int = 1           # number of wavelengths in the FoM
    wavelength_spacing: float = 0.01 # um between neighbouring wavelengths
    core: mp.Medium = field(default_factory=_ln)
    clad: mp.Medium = field(default_factory=_sio2)   # also used as the background everywhere
    eig_parity: int = mp.EVEN_Z      # in-plane E (TE); use mp.ODD_Z for Ez, mp.NO_PARITY for both
    beta: float = 300.0              # sharpness of the soft minimum over wavelengths (J is ~1e-3..1e-2)
    mu_loss: float = 0.1             # weight of the loss term (1 - T)^2 relative to the split term (kappa - 0.5)^2
    mirror_design: bool = True
    input_port: int = 1

    # ---- derived geometry (gaps from the design edge as in the splitter file)
    @property
    def px(self):
        return 1 / self.resolution

    def snap(self, v):
        return round(v / self.px) * self.px

    @property
    def Ny(self):
        return 2 * self.Ny_half

    @property
    def design_shape(self):
        return self.Nx, self.Ny_half if self.mirror_design else self.Ny

    @property
    def Dx(self):
        return self.Nx * self.pixel

    @property
    def Dy(self):
        return self.Ny * self.pixel

    @property
    def Sx(self):
        return self.snap(self.Dx + 3.0 + 2 * self.pml)

    @property
    def Sy(self):
        return self.snap(self.Dy + 3.0 + 2 * self.pml)

    @property
    def mon_x(self):
        return self.Dx / 2 + 1.0

    @property
    def src_x(self):
        return -(self.Dx / 2 + 1.2)

    @property
    def y_port(self):
        return self.snap(self.sep / 2)

    @property
    def y_input(self):
        if self.input_port not in (1, 2):
            raise ValueError("input_port must be 1 or 2")
        return self.y_port if self.input_port == 1 else -self.y_port

    @property
    def mon_height(self):
        return self.snap(self.sep)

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

def mirror_half(half, cfg):
    """(Nx, Ny_half) half -> (Nx, Ny) full design, symmetric about y = 0 (full[:, j] == full[:, Ny-1-j])."""
    h = np.asarray(half, dtype=float).reshape(cfg.Nx, cfg.Ny_half)
    return np.concatenate([h, np.flip(h, axis=-1)], axis=-1)


def fold_gradient(g_full, cfg):
    """Gradient on the full design (Nx*Ny,) -> gradient on the half (Nx*Ny_half,) by the chain rule."""
    g = np.asarray(g_full).reshape(cfg.Nx, cfg.Ny)
    return (g[:, :cfg.Ny_half] + np.flip(g[:, cfg.Ny_half:], axis=-1)).reshape(-1)


def _full_flat(design, cfg):
    return full_design(design, cfg).ravel()


# ----------------------------------------------------------------------------- builders

def _build_sim(cfg):
    dv = mp.MaterialGrid(mp.Vector3(cfg.Nx, cfg.Ny), cfg.clad, cfg.core, grid_type="U_MEAN")  # 0 = clad, 1 = core
    dr = mpa.DesignRegion(dv, volume=mp.Volume(center=mp.Vector3(), size=mp.Vector3(cfg.Dx, cfg.Dy)))

    Sx, yp = cfg.Sx, cfg.y_port
    geometry = [
        mp.Block(center=mp.Vector3(-Sx / 4,  yp), size=mp.Vector3(Sx / 2, cfg.w), material=cfg.core),  # input 1
        mp.Block(center=mp.Vector3(-Sx / 4, -yp), size=mp.Vector3(Sx / 2, cfg.w), material=cfg.core),  # input 2
        mp.Block(center=mp.Vector3( Sx / 4,  yp), size=mp.Vector3(Sx / 2, cfg.w), material=cfg.core),  # bar
        mp.Block(center=mp.Vector3( Sx / 4, -yp), size=mp.Vector3(Sx / 2, cfg.w), material=cfg.core),  # cross
        mp.Block(center=dr.center, size=dr.size, material=dv),                                          # design (on top)
    ]

    f = cfg.frequencies
    fwidth = max(0.2 * cfg.fcen, 3 * (f.max() - f.min()))            # pulse wide enough for the whole band
    src_kwargs = {} if cfg.eig_parity == mp.NO_PARITY else {"eig_parity": cfg.eig_parity}
    sources = [mp.EigenModeSource(
        mp.GaussianSource(cfg.fcen, fwidth=fwidth),
        eig_band=1, eig_kpoint=mp.Vector3(1), direction=mp.NO_DIRECTION,
        size=mp.Vector3(0, cfg.mon_height), center=mp.Vector3(cfg.src_x, cfg.y_input),
        **src_kwargs,
    )]

    sim = mp.Simulation(
        cell_size=mp.Vector3(cfg.Sx, cfg.Sy),
        boundary_layers=[mp.PML(cfg.pml)],
        geometry=geometry,
        sources=sources,
        default_material=cfg.clad,
        resolution=cfg.resolution,
    )
    return sim, dv, dr


def _monitors(sim, cfg):
    kw = {} if cfg.eig_parity == mp.NO_PARITY else {"eig_parity": cfg.eig_parity}
    size = mp.Vector3(y=cfg.mon_height)
    x, y = cfg.mon_x, cfg.y_input
    inp   = mpa.EigenmodeCoefficient(sim, mp.Volume(center=mp.Vector3(-x,  y), size=size), mode=1, **kw)
    refl  = mpa.EigenmodeCoefficient(sim, mp.Volume(center=mp.Vector3(-x,  y), size=size), mode=1,
                                     forward=False, **kw)
    iso   = mpa.EigenmodeCoefficient(sim, mp.Volume(center=mp.Vector3(-x, -y), size=size), mode=1,
                                     forward=False, **kw)
    bar   = mpa.EigenmodeCoefficient(sim, mp.Volume(center=mp.Vector3( x,  y), size=size), mode=1, **kw)
    cross = mpa.EigenmodeCoefficient(sim, mp.Volume(center=mp.Vector3( x, -y), size=size), mode=1, **kw)
    return inp, bar, cross, refl, iso


def _make_opt(sim, objectives, arguments, dr, cfg):
    common = dict(simulation=sim, objective_functions=objectives, objective_arguments=arguments,
                  design_regions=[dr])
    try:
        return mpa.OptimizationProblem(frequencies=list(cfg.frequencies), **common)
    except TypeError:                       # older Meep: only equally spaced frequencies
        f = cfg.frequencies
        df = (f.max() - f.min()) if len(f) > 1 else 0
        return mpa.OptimizationProblem(fcen=cfg.fcen, df=df, nf=len(f), **common)


def _build_opt(cfg, with_diagnostics=False):
    sim, dv, dr = _build_sim(cfg)
    inp, bar, cross, refl, iso = _monitors(sim, cfg)

    if not with_diagnostics:
        mu = cfg.mu_loss

        def J_3db(src, b, c):               # one value per wavelength; 0 = perfect lossless 50/50
            Tb = npa.abs(b) ** 2 / npa.abs(src) ** 2
            Tc = npa.abs(c) ** 2 / npa.abs(src) ** 2
            T = Tb + Tc
            kappa = Tc / (T + 1e-12)        # split ratio: independent of how much light is lost
            return -((kappa - 0.5) ** 2 + mu * (1 - T) ** 2)
        return _make_opt(sim, [J_3db], [inp, bar, cross], dr, cfg), sim, dv

    def T_bar(src, b, c, r, i):
        return npa.abs(b) ** 2 / npa.abs(src) ** 2

    def T_cross(src, b, c, r, i):
        return npa.abs(c) ** 2 / npa.abs(src) ** 2

    def R(src, b, c, r, i):
        return npa.abs(r) ** 2 / npa.abs(src) ** 2

    def I(src, b, c, r, i):
        return npa.abs(i) ** 2 / npa.abs(src) ** 2

    return _make_opt(sim, [T_bar, T_cross, R, I], [inp, bar, cross, refl, iso], dr, cfg), sim, dv


def _per_freq(v, nf):
    return np.real(np.ravel(np.asarray(v)))[:nf]


def _soft_min(J, beta):
    """Smooth minimum over wavelengths and its weights (sum to 1, leaning to the worst wavelength).
    Uses the mean inside the log, so equal values give exactly that value (no -ln(nf)/beta offset)."""
    J = np.asarray(J, dtype=float)
    a = -beta * J
    m = a.max()
    w = np.exp(a - m)
    fom = -(m + np.log(w.mean())) / beta
    return fom, w / w.sum()


def _aggregate_gradient(values, gradient, cfg):
    nf = cfg.n_wavelengths
    objective = values[0] if isinstance(values, (list, tuple)) else values
    fom, weights = _soft_min(_per_freq(objective, nf), cfg.beta)
    derivatives = np.asarray(gradient, dtype=float).reshape(cfg.Nx * cfg.Ny, nf)
    return fom, derivatives @ weights


# ----------------------------------------------------------------------------- 1) for the sampler

def make_sampler_sim(cfg=None):
    """Return (fom, gradient) on the configured sampler grid. The FoM is a soft minimum of
    -[(kappa - 0.5)^2 + mu_loss * (1 - T)^2], with T = T_bar + T_cross and kappa = T_cross / T;
    0 is a perfect lossless 3 dB coupler at every wavelength."""
    cfg = cfg or Config()
    def coupler_sim(struct_np, t, exp_name, prop_dir='top', save_inter=False, interval=1, flag_last=False):
        mp.verbosity(0)
        opt, _, _ = _build_opt(cfg, with_diagnostics=False)
        x = _full_flat(struct_np, cfg)
        opt.update_design([x])
        fom, g_full = _aggregate_gradient(*opt([x]), cfg)
        return fom, fold_gradient(g_full, cfg) if cfg.mirror_design else g_full

    return coupler_sim


# ----------------------------------------------------------------------------- 2) standalone metrics

def evaluate(design, cfg=None, verbose=False):
    """Forward run only (if your Meep supports need_gradient=False). Per wavelength: bar and cross
    transmission, reflection back into the excited input, and light leaving through the other input.
    Summary values are worst cases over the band."""
    cfg = cfg or Config()
    nf = cfg.n_wavelengths
    mp.verbosity(1 if verbose else 0)
    opt, _, _ = _build_opt(cfg, with_diagnostics=True)
    x = _full_flat(design, cfg)
    opt.update_design([x])
    try:
        res = opt([x], need_gradient=False)
    except TypeError:
        res = opt([x])
    f0 = res[0] if isinstance(res, tuple) else res
    Tb, Tc, R, I = (_per_freq(v, nf) for v in f0)

    T = Tb + Tc
    kappa = Tc / np.where(T > 0, T, np.nan)                    # share of transmitted power in the cross port
    J = -((kappa - 0.5) ** 2 + cfg.mu_loss * (1 - T) ** 2)    # same FoM as the sampler uses
    fom, _ = _soft_min(J, cfg.beta)
    leak = (1 - 2 * kappa) ** 2                                 # MZI dark-state leakage with two such couplers
    er_db = -10 * np.log10(np.maximum(leak, 1e-12))
    return {
        "fom": fom,
        "wavelengths": cfg.wavelengths,
        "T_bar": Tb, "T_cross": Tc, "R": R, "I": I,
        "kappa": kappa,
        "loss": 1 - T - R - I,                                  # radiation + higher-order modes
        "imbalance_max": float(np.nanmax(np.abs(kappa - 0.5))),
        "insertion_loss_db_max": float(np.max(-10 * np.log10(np.maximum(T, 1e-12)))),
        "mzi_extinction_db_min": float(np.nanmin(er_db)),
    }


# ----------------------------------------------------------------------------- 3) fields

def get_fields(design, cfg=None, component=None, wavelength=None):
    """One forward run; frequency-domain field at `wavelength` (default: center wavelength) over the
    whole cell for the physical design."""
    cfg = cfg or Config()
    mp.verbosity(0)
    sim, dv, _ = _build_sim(cfg)
    dv.update_weights(_full_flat(design, cfg))
    fields = _field_data(sim, cfg, component, wavelength)
    x, y, h = cfg.mon_x, cfg.y_input, cfg.mon_height
    fields["monitors"] = [(-x, y, h), (-x, -y, h), (x, y, h), (x, -y, h)]
    return fields


def _field_data(sim, cfg, component, wavelength):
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

    return {
        "field": fld,
        "component": "Ez" if comp == mp.Ez else "Hz",
        "intensity": np.abs(fld) ** 2,
        "eps": eps,
        "x": xs,
        "y": ys,
        "extent": [-cfg.Sx / 2, cfg.Sx / 2, -cfg.Sy / 2, cfg.Sy / 2],
    }


# ----------------------------------------------------------------------------- helpers

def full_design(design, cfg=None):
    """Return the physical (Nx, Ny) grid from the configured sampler grid."""
    cfg = cfg or Config()
    array = np.asarray(design, dtype=float)
    nx, ny = cfg.design_shape
    if array.size != nx * ny:
        raise ValueError(f"Design has {array.size} pixels, expected {nx}x{ny}")
    weights = np.clip(array, 0, 1).reshape(nx, ny)
    return mirror_half(weights, cfg) if cfg.mirror_design else weights
