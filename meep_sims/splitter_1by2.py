"""
1x2 splitter simulation for AdjointDiffusion.

One geometry definition, three ways to use it:

    make_sampler_sim(cfg)  -> function with the sampler's signature, returns (fom, gradient)
    evaluate(design, cfg)  -> dict with transmission per output, splitting ratio, reflection, loss
    get_fields(design, cfg) -> dict with the field at the design wavelength, permittivity and coordinates

`design` is a 64x64 (Nx x Ny) array in [0, 1], indexed [x, y] like the sampler passes it
(first array axis = Meep x, last = Meep y). 0 = cladding, 1 = core.
"""

from dataclasses import dataclass, field

import numpy as np
import meep as mp
import meep.adjoint as mpa
import autograd.numpy as npa


# ----------------------------------------------------------------------------- configuration

def _si3n4():
    return mp.Medium(index=2.0)


def _sio2():
    return mp.Medium(index=1.44)


@dataclass
class SplitterConfig:
    Nx: int = 64
    Ny: int = 64
    pixel: float = 3 / 64            # design pixel size (um): 3 um region at 64 px
    w: float = 1.0                   # waveguide width (um)
    sep: float = 2.0                 # center-to-center spacing of the two outputs (um)
    pml: float = 2.0                 # PML thickness (um)
    resolution: int = 21             # Meep pixels per um
    wavelength: float = 1.55         # um
    core: mp.Medium = field(default_factory=_si3n4)
    clad: mp.Medium = field(default_factory=_sio2)   # also used as the background everywhere
    in_mon_height: float = 2.0       # height of the input source / monitor (um)
    eig_parity: int = mp.NO_PARITY   # e.g. mp.EVEN_Z for in-plane E

    # Derived geometry. Gaps from the design region's edge follow the original setup:
    # monitors 1.0 um outside, source 1.2 um outside, PML starting 1.5 um outside.
    @property
    def px(self):
        return 1 / self.resolution

    def snap(self, v):
        """Round a length to the Meep grid (avoids 'not an integer number of pixels')."""
        return round(v / self.px) * self.px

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
        return self.Dx / 2 + 1.0         # 2.5 um for the 3 um region, as in the original

    @property
    def src_x(self):
        return -(self.Dx / 2 + 1.2)      # -2.7 um for the 3 um region

    @property
    def y_out(self):
        return self.snap(self.sep / 2)

    @property
    def out_mon_height(self):
        return self.snap(self.sep)

    @property
    def fcen(self):
        return 1 / self.wavelength


# ----------------------------------------------------------------------------- builders

def _build_sim(cfg):
    """Simulation with the full geometry and source. Returns (sim, design_grid, design_region)."""
    dv = mp.MaterialGrid(mp.Vector3(cfg.Nx, cfg.Ny), cfg.clad, cfg.core, grid_type="U_MEAN")  # 0 = clad, 1 = core
    dr = mpa.DesignRegion(dv, volume=mp.Volume(center=mp.Vector3(), size=mp.Vector3(cfg.Dx, cfg.Dy)))

    Sx, Sy, yo = cfg.Sx, cfg.Sy, cfg.y_out
    geometry = [
        mp.Block(center=mp.Vector3(x=-Sx / 4), size=mp.Vector3(Sx / 2, cfg.w), material=cfg.core),          # input
        mp.Block(center=mp.Vector3(x=Sx / 4, y=yo), size=mp.Vector3(Sx / 2, cfg.w), material=cfg.core),     # output 1
        mp.Block(center=mp.Vector3(x=Sx / 4, y=-yo), size=mp.Vector3(Sx / 2, cfg.w), material=cfg.core),    # output 2
        mp.Block(center=dr.center, size=dr.size, material=dv),                                              # design (on top)
    ]

    src_kwargs = {}
    if cfg.eig_parity != mp.NO_PARITY:
        src_kwargs["eig_parity"] = cfg.eig_parity
    sources = [mp.EigenModeSource(
        mp.GaussianSource(cfg.fcen, fwidth=0.2 * cfg.fcen),
        eig_band=1, eig_kpoint=mp.Vector3(1), direction=mp.NO_DIRECTION,
        size=mp.Vector3(0, cfg.in_mon_height), center=mp.Vector3(cfg.src_x),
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
    kw = {}
    if cfg.eig_parity != mp.NO_PARITY:
        kw["eig_parity"] = cfg.eig_parity
    inp = mpa.EigenmodeCoefficient(
        sim, mp.Volume(center=mp.Vector3(-cfg.mon_x, 0), size=mp.Vector3(y=cfg.in_mon_height)), mode=1, **kw)
    refl = mpa.EigenmodeCoefficient(
        sim, mp.Volume(center=mp.Vector3(-cfg.mon_x, 0), size=mp.Vector3(y=cfg.in_mon_height)), mode=1,
        forward=False, **kw)
    out1 = mpa.EigenmodeCoefficient(
        sim, mp.Volume(center=mp.Vector3(cfg.mon_x, cfg.y_out), size=mp.Vector3(y=cfg.out_mon_height)), mode=1, **kw)
    out2 = mpa.EigenmodeCoefficient(
        sim, mp.Volume(center=mp.Vector3(cfg.mon_x, -cfg.y_out), size=mp.Vector3(y=cfg.out_mon_height)), mode=1, **kw)
    return inp, out1, out2, refl


def _build_opt(cfg, with_diagnostics=False):
    """OptimizationProblem. Objective 0 is always the FoM used for guidance."""
    sim, dv, dr = _build_sim(cfg)
    inp, out1, out2, refl = _monitors(sim, cfg)

    if not with_diagnostics:
        def J_total(src, o1, o2):
            return (npa.abs(o1) ** 2 + npa.abs(o2) ** 2) / npa.abs(src) ** 2
        objectives, arguments = [J_total], [inp, out1, out2]
    else:
        # Every objective receives all arguments, in this order.
        def J_total(src, o1, o2, r):
            return (npa.abs(o1) ** 2 + npa.abs(o2) ** 2) / npa.abs(src) ** 2

        def J_1(src, o1, o2, r):
            return npa.abs(o1) ** 2 / npa.abs(src) ** 2

        def J_2(src, o1, o2, r):
            return npa.abs(o2) ** 2 / npa.abs(src) ** 2

        def J_r(src, o1, o2, r):
            return npa.abs(r) ** 2 / npa.abs(src) ** 2
        objectives, arguments = [J_total, J_1, J_2, J_r], [inp, out1, out2, refl]

    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=objectives,
        objective_arguments=arguments,
        design_regions=[dr],
        fcen=cfg.fcen,
        df=0,
        nf=1,
    )
    return opt, sim, dv


def _prep(design, cfg):
    """Accept (Nx, Ny), (1, 1, Nx, Ny), (Nx, Ny, 1) or flattened; clip to [0, 1]; return flat array."""
    arr = np.squeeze(np.asarray(design, dtype=float)).copy()
    if arr.size != cfg.Nx * cfg.Ny:
        raise ValueError(f"design has {arr.size} values, expected {cfg.Nx}x{cfg.Ny} = {cfg.Nx * cfg.Ny}")
    return np.clip(arr, 0.0, 1.0).flatten()


def _scalar(v):
    return float(np.real(np.ravel(v)[0]))


# ----------------------------------------------------------------------------- 1) for the sampler

def make_sampler_sim(cfg=None):
    """Returns a function with the signature p_sample expects: (fom, gradient)."""
    cfg = cfg or SplitterConfig()

    def splitter_sim(struct_np, t, exp_name, prop_dir='top', save_inter=False, interval=1, flag_last=False):
        mp.verbosity(0)
        opt, _, _ = _build_opt(cfg, with_diagnostics=False)
        x = _prep(struct_np, cfg)
        opt.update_design([x])
        f0, g = opt([x])
        return _scalar(f0), np.asarray(g)

    return splitter_sim


# ----------------------------------------------------------------------------- 2) standalone metrics

def evaluate(design, cfg=None, verbose=False):
    """Forward run only (no adjoint if your Meep supports need_gradient=False).
    Returns transmission into each output's fundamental mode, ratio, reflection and remaining loss."""
    cfg = cfg or SplitterConfig()
    mp.verbosity(1 if verbose else 0)
    opt, _, _ = _build_opt(cfg, with_diagnostics=True)
    x = _prep(design, cfg)
    opt.update_design([x])
    try:
        res = opt([x], need_gradient=False)
    except TypeError:                       # older Meep: no need_gradient keyword (also runs adjoints)
        res = opt([x])
    f0 = res[0] if isinstance(res, tuple) else res
    T_total, T1, T2, R = (_scalar(v) for v in f0)
    return {
        "fom": T_total,
        "T1": T1,
        "T2": T2,
        "ratio_1": T1 / T_total if T_total > 0 else float("nan"),   # fraction of transmitted power in output 1
        "R": R,                                                      # back into the input fundamental mode
        "loss": 1.0 - T_total - R,                                   # radiation + higher-order modes
    }


# ----------------------------------------------------------------------------- 3) fields

def get_fields(design, cfg=None, component=None):
    """Run one forward simulation and return the frequency-domain field at the design wavelength.

    Returns a dict:
        field      complex array [x, y]: the field component that is actually excited
        component  "Ez" or "Hz"
        intensity  |field|^2
        eps        relative permittivity on the same region (Meep's smoothed grid)
        x, y       coordinate vectors (um) for the field array
        extent     [xmin, xmax, ymin, ymax] (um), for imshow(..., origin="lower", extent=extent)
        monitors   list of (x, y_center, height) for the input and two output monitors
    Arrays are indexed [x, y]; use .T with origin="lower" to plot x horizontally.
    """
    cfg = cfg or SplitterConfig()
    mp.verbosity(0)
    sim, dv, _ = _build_sim(cfg)
    dv.update_weights(_prep(design, cfg))

    region = dict(center=mp.Vector3(), size=mp.Vector3(cfg.Sx, cfg.Sy))
    comps = [component] if component is not None else [mp.Ez, mp.Hz]
    dft = sim.add_dft_fields(comps, cfg.fcen, 0, 1, **region)
    try:
        sim.run(until_after_sources=mp.stop_when_dft_decayed())
    except AttributeError:                  # older Meep
        sim.run(until_after_sources=400)

    fields = {c: sim.get_dft_array(dft, c, 0) for c in comps}
    comp = max(fields, key=lambda c: np.abs(fields[c]).max())     # the polarization actually excited
    field = fields[comp]
    eps = sim.get_array(component=mp.Dielectric, **region)

    try:                                    # exact coordinates of the DFT grid
        xs, ys, _, _ = sim.get_array_metadata(dft_cell=dft)
        xs, ys = np.asarray(xs), np.asarray(ys)
    except Exception:
        xs = np.linspace(-cfg.Sx / 2, cfg.Sx / 2, field.shape[0])
        ys = np.linspace(-cfg.Sy / 2, cfg.Sy / 2, field.shape[1])

    return {
        "field": field,
        "component": "Ez" if comp == mp.Ez else "Hz",
        "intensity": np.abs(field) ** 2,
        "eps": eps,
        "x": xs,
        "y": ys,
        "extent": [-cfg.Sx / 2, cfg.Sx / 2, -cfg.Sy / 2, cfg.Sy / 2],
        "monitors": [(-cfg.mon_x, 0.0, cfg.in_mon_height),
                     (cfg.mon_x, cfg.y_out, cfg.out_mon_height),
                     (cfg.mon_x, -cfg.y_out, cfg.out_mon_height)],
    }


# ----------------------------------------------------------------------------- helpers

def load_png(path, cfg=None, match_image_orientation=False):
    """Load a dataset PNG as a 0/1 array in the sampler's [x, y] convention.
    match_image_orientation=True reorders it so Meep shows it the way the PNG looks (image top = +y)."""
    from PIL import Image
    cfg = cfg or SplitterConfig()
    arr = (np.asarray(Image.open(path).convert("L"), dtype=float) / 255.0 > 0.5).astype(float)
    if arr.shape != (cfg.Nx, cfg.Ny):
        raise ValueError(f"{path} is {arr.shape}, expected {(cfg.Nx, cfg.Ny)}")
    return np.flipud(arr).T if match_image_orientation else arr
