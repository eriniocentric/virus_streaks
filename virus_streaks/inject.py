"""
Fake streaks for validation, added to the real fibre spectra as they are read
(io.read_shot(..., inject=...)), so detection is tested against the real
noise and systematics of an exposure.

Spectral shapes here are TOYS for testing the machinery: a 5778 K blackbody
with Gaussian Fraunhofer dips, and a meteor made of emission lines on a weak
continuum. They are not models of real objects.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .io import FLUX_PER_A
from .fit import fiber_profile
from .classify import METEOR_LINES, SOLAR_LINES

H, C, K = 6.626e-27, 2.998e10, 1.381e-16


def _norm(wave, f, band=(3550, 5450)):
    m = (wave >= band[0]) & (wave <= band[1])
    return f / np.mean(f[m])


def toy_solar(wave):
    lam = wave * 1e-8
    bb = 1.0 / lam ** 5 / (np.exp(H * C / (lam * K * 5778.0)) - 1)
    f = bb.copy()
    depth = {"Ca II K": 0.75, "Ca II H": 0.7, "Ca I 4227": 0.35, "G band": 0.25,
             "H gamma": 0.4, "Fe I 4384": 0.35, "H beta": 0.4, "Mg I b": 0.3}
    for name, (w0, hw) in SOLAR_LINES.items():
        sig = max(2.4, hw / 2.0)
        f *= 1 - depth[name] * np.exp(-0.5 * ((wave - w0) / sig) ** 2)
    return _norm(wave, f)


def toy_meteor(wave, cont_frac=0.3, seed=0):
    rng = np.random.default_rng(seed)
    f = np.full(wave.shape, cont_frac)
    for name, (w0, hw) in METEOR_LINES.items():
        amp = rng.uniform(2, 8) * (3 if name.startswith("Ca II") or name.startswith("Mg I b") else 1)
        f += amp * np.exp(-0.5 * ((wave - w0) / 2.4) ** 2)
    return _norm(wave, f)


def flat(wave):
    return np.ones_like(wave)


@dataclass
class FakeStreak:
    expnum: int
    theta: float            # deg, normal angle of x cos + y sin = rho
    rho: float              # arcsec
    A: float                # band-mean line density, 1e-17 erg/s/cm^2/A per arcsec
    sigma: float = 1.0      # arcsec, Gaussian width of the trail
    t_range: tuple = (-np.inf, np.inf)   # along-track extent (arcsec)
    shape: str = "solar"    # solar | meteor | flat

    def spectrum(self, wave):
        return {"solar": toy_solar, "meteor": toy_meteor, "flat": flat}[self.shape](wave)


@dataclass
class Injector:
    streaks: list = field(default_factory=list)

    def __call__(self, rows, expnum, x, y, wave):
        out = np.zeros((len(rows), len(wave)), np.float32)
        for s in self.streaks:
            m = expnum == s.expnum
            if not m.any():
                continue
            t = np.deg2rad(s.theta)
            d = x[m] * np.cos(t) + y[m] * np.sin(t) - s.rho
            al = -x[m] * np.sin(t) + y[m] * np.cos(t)
            g = fiber_profile(d, s.sigma) * ((al >= s.t_range[0]) & (al <= s.t_range[1]))
            if not np.any(g > 1e-6):
                continue
            # calfib is per 2 A: divide the per-A model by FLUX_PER_A
            out[m] += (g[:, None] * (s.A / FLUX_PER_A) * s.spectrum(wave)[None, :]).astype(np.float32)
        return out


def inject_bandflux(sd, streak, band="broad"):
    """Fast path for completeness tests: add a streak directly to the band
    fluxes already read (equivalent to injecting a spectrum whose band mean
    is streak.A). Returns a modified copy of sd.flux[band]."""
    f = sd.flux[band].copy().astype(float)
    m = sd.expnum == streak.expnum
    t = np.deg2rad(streak.theta)
    d = sd.x[m] * np.cos(t) + sd.y[m] * np.sin(t) - streak.rho
    al = -sd.x[m] * np.sin(t) + sd.y[m] * np.cos(t)
    g = fiber_profile(d, streak.sigma) * ((al >= streak.t_range[0]) & (al <= streak.t_range[1]))
    f[m] += streak.A * g
    return f
