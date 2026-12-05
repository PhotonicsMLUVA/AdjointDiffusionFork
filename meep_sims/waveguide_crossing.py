"""Four-port lithium-niobate crossing with west-to-east excitation."""

from dataclasses import dataclass, field

import autograd.numpy as npa
import meep as mp
import meep.adjoint as mpa
import numpy as np

from guided_diffusion.symmetry import project_d4
from meep_sims.splitter_2by2_3dB import (
    _aggregate_gradient,
    _field_data,
    _ln,
    _make_opt,
    _per_freq,
    _sio2,
    _soft_min,
)


@dataclass
class Config:
    Nx: int = 64
    pixel: float = 3 / 64
    w: float = 1.0
    pml: float = 2.0
    resolution: int = 21
    center_wavelength: float = 1.55
    n_wavelengths: int = 5
    wavelength_spacing: float = 0.02
    core: mp.Medium = field(default_factory=_ln)
    clad: mp.Medium = field(default_factory=_sio2)
    eig_parity: int = mp.EVEN_Z
    beta: float = 30.0
    enforce_d4: bool = False

    @property
    def Ny(self):
        return self.Nx

    @property
    def Dx(self):
        return self.Nx * self.pixel

    @property
    def Dy(self):
        return self.Dx

    @property
    def Sx(self):
        return round((self.Dx + 3 + 2 * self.pml) * self.resolution) / self.resolution

    @property
    def Sy(self):
        return self.Sx

    @property
    def mon_offset(self):
        return self.Dx / 2 + 1

    @property
    def mon_width(self):
        return round(2 * self.w * self.resolution) / self.resolution

    @property
    def wavelengths(self):
        offsets = np.arange(self.n_wavelengths) - (self.n_wavelengths - 1) / 2
        return self.center_wavelength + offsets * self.wavelength_spacing

    @property
    def frequencies(self):
        return 1 / self.wavelengths

    @property
    def fcen(self):
        return 1 / self.center_wavelength


def full_design(design, cfg=None):
    """Map sampler weights to the full crossing grid."""
    cfg = cfg or Config()
    weights = np.asarray(design, dtype=float)
    if weights.size != cfg.Nx * cfg.Ny:
        raise ValueError(f"Design has {weights.size} pixels, expected {cfg.Nx}x{cfg.Ny}")
    weights = np.clip(weights, 0, 1).reshape(cfg.Nx, cfg.Ny)
    return project_d4(weights) if cfg.enforce_d4 else weights


def _build_sim(cfg):
    grid = mp.MaterialGrid(mp.Vector3(cfg.Nx, cfg.Ny), cfg.clad, cfg.core, grid_type="U_MEAN")
    region = mpa.DesignRegion(grid, volume=mp.Volume(center=mp.Vector3(), size=mp.Vector3(cfg.Dx, cfg.Dy)))
    geometry = [
        mp.Block(center=mp.Vector3(), size=mp.Vector3(cfg.Sx, cfg.w), material=cfg.core),
        mp.Block(center=mp.Vector3(), size=mp.Vector3(cfg.w, cfg.Sy), material=cfg.core),
        mp.Block(center=region.center, size=region.size, material=grid),
    ]
    frequencies = cfg.frequencies
    width = max(0.2 * cfg.fcen, 3 * (frequencies.max() - frequencies.min()))
    source = mp.EigenModeSource(
        mp.GaussianSource(cfg.fcen, fwidth=width),
        eig_band=1, eig_kpoint=mp.Vector3(1), direction=mp.NO_DIRECTION,
        center=mp.Vector3(-cfg.Dx / 2 - 1.2), size=mp.Vector3(0, cfg.mon_width),
        eig_parity=cfg.eig_parity,
    )
    simulation = mp.Simulation(
        cell_size=mp.Vector3(cfg.Sx, cfg.Sy), boundary_layers=[mp.PML(cfg.pml)],
        geometry=geometry, sources=[source], default_material=cfg.clad, resolution=cfg.resolution,
    )
    return simulation, grid, region


def _monitors(simulation, cfg):
    offset, width = cfg.mon_offset, cfg.mon_width
    west = mp.Volume(center=mp.Vector3(-offset), size=mp.Vector3(0, width))
    east = mp.Volume(center=mp.Vector3(offset), size=mp.Vector3(0, width))
    north = mp.Volume(center=mp.Vector3(0, offset), size=mp.Vector3(width, 0))
    south = mp.Volume(center=mp.Vector3(0, -offset), size=mp.Vector3(width, 0))
    ports = ((west, True), (east, True), (north, True), (south, False), (west, False))
    return [mpa.EigenmodeCoefficient(simulation, volume, mode=1, forward=forward, eig_parity=cfg.eig_parity)
            for volume, forward in ports]


def _power(source, mode):
    return npa.abs(mode) ** 2 / npa.maximum(npa.abs(source) ** 2, 1e-12)


def _merit(through, north, south, reflection):
    return through - north - south - reflection


def _objective(source, *modes):
    return _merit(*(_power(source, mode) for mode in modes))


def _port_power(index):
    def objective(source, *modes):
        return _power(source, modes[index])
    return objective


def make_sampler_sim(cfg=None):
    """Guide toward high through transmission and low crosstalk and reflection."""
    cfg = cfg or Config()

    def crossing(design, t, exp_name, prop_dir="top", save_inter=False, interval=1, flag_last=False):
        mp.verbosity(0)
        sim, _, region = _build_sim(cfg)
        opt = _make_opt(sim, [_objective], _monitors(sim, cfg), region, cfg)
        weights = full_design(design, cfg)
        if cfg.enforce_d4 and flag_last:
            weights = (weights >= 0.5).astype(float)
        fom, gradient = _aggregate_gradient(*opt([weights.ravel()]), cfg)
        if cfg.enforce_d4:
            gradient = project_d4(gradient.reshape(cfg.Nx, cfg.Ny)).ravel()
        return fom, gradient

    return crossing


def evaluate(design, cfg=None, verbose=False):
    """Measure modal powers over the wavelength band for west incidence."""
    cfg = cfg or Config()
    mp.verbosity(1 if verbose else 0)
    sim, _, region = _build_sim(cfg)
    opt = _make_opt(sim, [_port_power(i) for i in range(4)], _monitors(sim, cfg), region, cfg)
    values, _ = opt([full_design(design, cfg).ravel()], need_gradient=False)
    through, north, south, reflection = (_per_freq(value, cfg.n_wavelengths) for value in values)
    return {
        "fom": _soft_min(_merit(through, north, south, reflection), cfg.beta)[0],
        "wavelengths": cfg.wavelengths,
        "T_through": through,
        "T_north": north,
        "T_south": south,
        "R": reflection,
        "loss": 1 - through - north - south - reflection,
        "insertion_loss_db_max": float(np.max(-10 * np.log10(np.maximum(through, 1e-12)))),
        "crosstalk_max": float(np.max(north + south)),
    }


def get_fields(design, cfg=None, component=None, wavelength=None):
    """Return the frequency-domain field over the crossing at the chosen wavelength."""
    cfg = cfg or Config()
    mp.verbosity(0)
    sim, grid, _ = _build_sim(cfg)
    grid.update_weights(full_design(design, cfg).ravel())
    return _field_data(sim, cfg, component, wavelength)
