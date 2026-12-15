"""
Spectrum of a fitted streak.

The streak spectrum is the optimal (profile-weighted) estimate of the line
density A(lambda) [1e-17 erg/s/cm^2/A per arcsec of trail]:

    A(l) = sum_i g_i (S_i(l) - B_i(l)) / e_i(l)^2  /  sum_i g_i^2 / e_i(l)^2

over fibres i of the streak's exposure lying on the track (|d| < 2.5 sigma
or 2", inside the detected extent). B_i is the background at that fibre:
  >=2 exposures : the same sky position in the other exposures (removes sky,
                  stars and galaxies under the track)
  1 exposure    : the median spectrum of off-track fibres (8-30") in the same
                  IFU, excluding bright fibres
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.spatial import cKDTree

from .io import WAVE, read_spectra
from .fit import fiber_profile, _geometry


def extract_spectrum(sd, rm, fit, ext, sky="calfib", inject=None, off=(8.0, 30.0)):
    th, rh, sg = fit["theta"], fit["rho"], fit["sigma"]
    e = rm["expnum"]
    me = np.flatnonzero((sd.expnum == e) & (sd.ngood >= 50))
    d, t = _geometry(sd.x[me], sd.y[me], th, rh)
    tlo, thi = (ext["t_start"], ext["t_end"]) if ext and "t_start" in ext else (-np.inf, np.inf)
    on = me[(np.abs(d) < max(2.0, 2.5 * sg)) & (t >= tlo) & (t <= thi)]
    if len(on) < 3:
        return None
    d_on, _ = _geometry(sd.x[on], sd.y[on], th, rh)
    g = fiber_profile(d_on, sg)

    if sd.n_exp > 1:
        ot = np.flatnonzero((sd.expnum != e) & (sd.ngood >= 50))
        tree = cKDTree(np.c_[sd.x[ot], sd.y[ot]])
        dist, idx = tree.query(np.c_[sd.x[on], sd.y[on]], k=6, distance_upper_bound=2.0)
        valid = np.isfinite(dist)
        nb_rows = np.unique(ot[idx[valid]])
        rows = np.unique(np.r_[on, nb_rows])
    else:
        z_all = np.full(len(sd.x), np.nan)
        z_all[rm["idx"]] = rm["z"]
        offm = me[(np.abs(d) > off[0]) & (np.abs(d) < off[1]) & (np.abs(z_all[me]) < 3)]
        offm = offm[np.isin(sd.ifu[offm], sd.ifu[on])]
        rows = np.unique(np.r_[on, offm])

    spec, err = read_spectra(sd.path, sd.row[rows], sky=sky, inject=inject, dq_mask=sd.dq_mask,
                             expnum=sd.expnum[rows], x=sd.x[rows], y=sd.y[rows])
    pos = {r: k for k, r in enumerate(rows)}
    S = spec[[pos[r] for r in on]]
    E = err[[pos[r] for r in on]]

    if sd.n_exp > 1:
        rel = {ex.expnum: ex.relflux for ex in sd.exposures}
        B = np.full_like(S, np.nan)
        relme = rel[e]
        for k in range(len(on)):
            ok = valid[k]
            if not ok.any():
                continue
            nr = ot[idx[k][ok]]
            w = np.exp(-0.5 * (dist[k][ok] / 1.0) ** 2)
            sp = np.array([spec[pos[r]] / rel[sd.expnum[r]] for r in nr])
            ww = np.where(np.isfinite(sp), w[:, None], 0.0)
            B[k] = relme * np.nansum(sp * ww, 0) / np.maximum(ww.sum(0), 1e-12)
    else:
        B = np.full_like(S, np.nan)
        for u in np.unique(sd.ifu[on]):
            om = [pos[r] for r in offm if sd.ifu[r] == u]
            if len(om) < 5:
                om = [pos[r] for r in offm]
            with warnings.catch_warnings():   # wavelengths with no valid pixel give NaN,
                warnings.simplefilter("ignore", RuntimeWarning)   # which get zero weight below
                med = np.nanmedian(spec[om], 0)
            B[sd.ifu[on] == u] = med
    R = S - B
    w = np.where(np.isfinite(R) & np.isfinite(E) & (E > 0), 1.0 / E ** 2, 0.0)
    num = np.nansum(np.where(w > 0, g[:, None] * R * w, 0), 0)
    den = (g[:, None] ** 2 * w).sum(0)
    A = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
    eA = np.where(den > 0, 1.0 / np.sqrt(np.maximum(den, 1e-30)), np.nan)
    return dict(wave=WAVE.copy(), A=A, eA=eA, n_fib=len(on))
