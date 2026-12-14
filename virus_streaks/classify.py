"""
Meteor vs satellite from the streak spectrum, with no template.

Reflected sunlight shows the solar absorption lines; a meteor shows emission
from the same atoms (Ca II H&K, Mg I b, Fe I, Ca I) plus others. Each line's
residual against a smooth continuum is measured in a window, as an S/N:
emission > 0, absorption < 0. Line list (air wavelengths, Angstrom):
standard solar Fraunhofer features and the brightest meteor emission lines
in 3500-5500 A.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

# lines that are emission in meteors (half-window in A)
METEOR_LINES = {
    "Fe I 3581": (3581.2, 5), "Fe I 3720": (3719.9, 5), "Fe I 3735": (3734.9, 5),
    "Fe I 3749": (3749.5, 5), "Mg I 3832/38": (3835.0, 7), "Fe I 3860": (3859.9, 5),
    "Ca II K": (3933.7, 6), "Ca II H": (3968.5, 6), "Fe I 4046": (4045.8, 5),
    "Ca I 4227": (4226.7, 5), "Fe I 4384": (4383.5, 5), "Mg I b": (5175.0, 12),
}
# solar absorption features (half-window in A)
SOLAR_LINES = {
    "Ca II K": (3933.7, 8), "Ca II H": (3968.5, 8), "Ca I 4227": (4226.7, 5),
    "G band": (4305.0, 12), "H gamma": (4340.5, 6), "Fe I 4384": (4383.5, 5),
    "H beta": (4861.3, 6), "Mg I b": (5175.0, 14),
}


def continuum(wave, A, width=61):
    """Smooth continuum: running median (~120 A) then boxcar, NaN-safe."""
    v = np.where(np.isfinite(A), A, np.nanmedian(A))
    return uniform_filter1d(median_filter(v, size=width, mode="nearest"), 15, mode="nearest")


def line_snr(wave, A, eA, cont, lines):
    out = {}
    for name, (w0, hw) in lines.items():
        m = (np.abs(wave - w0) <= hw) & np.isfinite(A) & np.isfinite(eA)
        if m.sum() < 2:
            out[name] = np.nan
            continue
        out[name] = float(np.sum(A[m] - cont[m]) / np.sqrt(np.sum(eA[m] ** 2)))
    return out


def classify(wave, A, eA, em_thresh=4.0, abs_thresh=3.0):
    good = np.isfinite(A) & np.isfinite(eA) & (eA > 0) & (wave > 3550) & (wave < 5450)
    if good.sum() < 100:
        return dict(label="unclassified", reason="too few good pixels")
    cont = continuum(wave, np.where(good, A, np.nan))
    em = line_snr(wave, np.where(good, A, np.nan), eA, cont, METEOR_LINES)
    ab = line_snr(wave, np.where(good, A, np.nan), eA, cont, SOLAR_LINES)
    n_em = int(sum(v > em_thresh for v in em.values() if np.isfinite(v)))
    n_abs = int(sum(v < -abs_thresh for v in ab.values() if np.isfinite(v)))
    em_sum = float(sum(max(v, 0) for v in em.values() if np.isfinite(v)))
    abs_sum = float(sum(max(-v, 0) for v in ab.values() if np.isfinite(v)))
    # fraction of in-band flux in significant narrow positive features
    resid = (A - cont) / eA
    pos = good & (resid > 4)
    f_em = float(np.nansum((A - cont)[pos]) / max(np.nansum(A[good]), 1e-30))
    cont_snr = float(np.nansum(A[good]) / np.sqrt(np.nansum(eA[good] ** 2)))
    if n_em >= 3 and em_sum > 2 * abs_sum:
        label = "meteor"
    elif n_abs >= 2 and n_em <= 1:
        label = "satellite"
    elif n_em <= 1 and cont_snr > 20 and f_em < 0.05:
        label = "satellite?"      # continuum without lines either way
    else:
        label = "unclassified"
    return dict(label=label, n_emission=n_em, n_absorption=n_abs, emission_sum=em_sum,
                absorption_sum=abs_sum, f_emission=f_em, cont_snr=cont_snr,
                emission=em, absorption=ab)
