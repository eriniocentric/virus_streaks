"""
Per-exposure residual maps used for detection.

For each exposure we build, per fiber:
  r   : band flux with the static sky removed (single exposure: per-amp
        median; >=2 exposures: minus the same sky position seen in the other
        exposures, which also removes stars and galaxies)
  s   : robust noise of r (per-amp 1.4826 * MAD)
  z   : r / s after removing the pattern common to every IFU (per fiber slot)
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

MIN_GOOD_PIX = 50


def _robust(v):
    med = np.median(v)
    return med, 1.4826 * np.median(np.abs(v - med))


def per_amp_normalise(r, amp, good, min_n=20):
    """Subtract the per-amp median and divide by the per-amp robust sigma."""
    z = np.full(r.shape, np.nan)
    s = np.full(r.shape, np.nan)
    order = np.argsort(amp, kind="stable")
    a_sorted = amp[order]
    cuts = np.flatnonzero(a_sorted[1:] != a_sorted[:-1]) + 1
    for grp in np.split(order, cuts):
        gg = grp[good[grp]]
        if len(gg) < min_n:
            continue
        med, mad = _robust(r[gg])
        if mad <= 0:
            continue
        z[gg] = (r[gg] - med) / mad
        s[gg] = mad
    return z, s


def slot_correct(z, amp, fibnum):
    """Remove the median z of each fiber slot (amp letters + fibnum) over IFUs.
    Catches patterns that repeat in every IFU (edge fibres, CCD rows)."""
    side = np.array([a[-2:] for a in amp])
    key = np.char.add(side, fibnum.astype("U3"))
    out = z.copy()
    ok = np.isfinite(z)
    uk, inv = np.unique(key, return_inverse=True)
    for k in range(len(uk)):
        s = (inv == k) & ok
        if s.sum() >= 10:
            out[s] -= np.median(z[s])
    return out


MIN_OTHER_FIBRES = 2000   # usable fibres needed in the other exposures for a dither difference


def dither_difference(sd, band, expnum, radius=2.0, sigma=1.0):
    """Band flux of `expnum` minus the flux at the same sky positions in the
    other exposures (Gaussian-weighted over fibres within `radius` arcsec),
    each exposure first divided by its relative throughput."""
    f = sd.flux[band].astype(float)
    rel = np.array([sd.exposure(e).relflux for e in sd.expnum]) if sd.n_exp > 1 else np.ones(len(f))
    fn = f / rel
    me = sd.expnum == expnum
    ot = (~me) & (sd.ngood >= MIN_GOOD_PIX)
    # remove each exposure's own per-amp offsets first so sky-level changes cancel
    fo = fn.copy()
    key = np.char.add(sd.amp, sd.expnum.astype("U2"))
    uk, inv = np.unique(key, return_inverse=True)
    goodpix = sd.ngood >= MIN_GOOD_PIX
    for k in range(len(uk)):
        aa = inv == k
        g = aa & goodpix
        if g.sum() > 20:
            fo[aa] -= np.median(fn[g])
    tree = cKDTree(np.c_[sd.x[ot], sd.y[ot]])
    dist, idx = tree.query(np.c_[sd.x[me], sd.y[me]], k=6, distance_upper_bound=radius)
    valid = np.isfinite(dist)
    idx = np.where(valid, idx, 0)
    w = np.where(valid, np.exp(-0.5 * (dist / sigma) ** 2), 0.0)
    vals = fo[ot][idx]
    wsum = w.sum(1)
    model = (vals * w).sum(1) / np.maximum(wsum, 1e-12)
    r = np.where(wsum > 0, fo[me] - model, np.nan)
    return r


def residual_map(sd, expnum, band="broad", use_difference=None):
    """Return dict with per-fiber arrays for one exposure:
    idx (indices into sd arrays), r (flux residual), s (noise), z (S/N)."""
    if use_difference is None:
        use_difference = sd.n_exp > 1
    if use_difference and np.sum((sd.expnum != expnum) & (sd.ngood >= MIN_GOOD_PIX)) < MIN_OTHER_FIBRES:
        use_difference = False   # other exposures (almost) entirely masked: treat as a single exposure
    me = np.flatnonzero(sd.expnum == expnum)
    good = sd.ngood[me] >= MIN_GOOD_PIX
    if use_difference:
        r = dither_difference(sd, band, expnum)
        good &= np.isfinite(r)
        r = np.where(good, r, 0.0)
    else:
        r = sd.flux[band][me].astype(float)
    z, s = per_amp_normalise(r, sd.amp[me], good)
    # flux-unit residual about the per-amp median
    rr = z * s
    z = slot_correct(z, sd.amp[me], sd.fibnum[me])
    ok = np.isfinite(z)
    return dict(idx=me[ok], r=rr[ok], s=s[ok], z=z[ok], expnum=expnum,
                mode="difference" if use_difference else "single")
