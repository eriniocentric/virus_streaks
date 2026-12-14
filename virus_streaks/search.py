"""
Whole-focal-plane line search on one exposure's residual map.

Line: x cos(theta) + y sin(theta) = rho, in tangent-plane arcsec (x East,
y North). theta in [0, 180) deg.

For every angle (0.25 deg steps) fibres are binned in rho (1" bins) and by
IFU. For each trail width sigma, a Gaussian matched filter across the track
gives, per IFU crossing,
    S/N = sum(z g) / sqrt(sum g^2)      with z minus the local background,
the local background being the mean z in bands 2.5 sigma + 4" to +16" either
side of the strip, in the same IFU (the search-stage version of the fit's
per-IFU constant). Each IFU's S/N is clipped to +-cap and summed over IFUs,
so one star, galaxy or bad amp cannot make a line. Significance: that score
relative to the median and robust spread of all well-covered strips at the
same angle and width, because noise is correlated along fibre rows and so
differs with angle relative to the IFU grid.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d


def line_search(x, y, z, ifu, dtheta=0.25, drho=1.0, rmax=None, sigmas=(1.0, 2.0, 4.0, 8.0),
                cap=3.0, zclip=4.0, min_ifu=5, min_fib=3.0, widths=None, zmode="clip", combine="trim"):
    """zmode: 'clip' limits |z| to zclip (keeps bright streaks); 'drop' sets
    fibres beyond zclip to zero (stars and galaxies no longer add to lines;
    best for faint streaks). combine: 'trim' = sqrt(n-2) x mean of the per-IFU
    S/N after dropping the highest and lowest IFU (one star or bad amp cannot
    make a line, and a real streak keeps its full S/N); 'cap' = sum of per-IFU
    S/N clipped to +-cap. widths is accepted for compatibility and ignored."""
    if rmax is None:
        rmax = float(np.ceil(np.max(np.hypot(x, y)) / drho + 2) * drho)
    th = np.deg2rad(np.arange(0.0, 180.0, dtheta))
    nr = int(round(2 * rmax / drho))
    uifu, ii = np.unique(ifu, return_inverse=True)
    nifu = len(uifu)
    zc = np.clip(z, -zclip, zclip) if zmode == "clip" else np.where(np.abs(z) < zclip, z, 0.0)
    zc = (zc - np.median(zc)).astype(np.float32)
    shape = (len(th), nr)
    raw = {sg: np.zeros(shape) for sg in sigmas}
    cov = {sg: np.zeros(shape, np.int16) for sg in sigmas}
    det = {sg: np.zeros(shape, np.int16) for sg in sigmas}
    c, s = np.cos(th), np.sin(th)
    for k in range(len(th)):
        rho = x * c[k] + y * s[k]
        ir = np.floor((rho + rmax) / drho).astype(int)
        ok = (ir >= 0) & (ir < nr)
        key = ir[ok] * nifu + ii[ok]
        S = np.bincount(key, weights=zc[ok], minlength=nr * nifu).reshape(nr, nifu)
        N = np.bincount(key, minlength=nr * nifu).reshape(nr, nifu).astype(float)
        for sg in sigmas:
            sb = max(sg, 0.6) / drho          # Gaussian width in bins (fibre adds ~0.4")
            Sg = gaussian_filter1d(S, sb, axis=0, mode="constant")
            Ng = gaussian_filter1d(N, sb, axis=0, mode="constant")              # sum g
            Ng2 = gaussian_filter1d(N, sb / np.sqrt(2), axis=0, mode="constant") / (2 * np.sqrt(np.pi) * sb)
            # sum g^2 (kernel normalised to unit sum: g^2 integrates to 1/(2 sqrt(pi) sb))
            # local background: mean z in two side bands
            inner = 2.5 * sg + 4.0
            outer = inner + 12.0
            wo = int(round(2 * outer / drho)) | 1
            wi = int(round(2 * inner / drho)) | 1
            So = uniform_filter1d(S, wo, axis=0, mode="constant") * wo - uniform_filter1d(S, wi, axis=0, mode="constant") * wi
            No = uniform_filter1d(N, wo, axis=0, mode="constant") * wo - uniform_filter1d(N, wi, axis=0, mode="constant") * wi
            bkg = np.where(No > 5, So / np.maximum(No, 1e-9), 0.0)
            num = Sg - bkg * Ng
            # coverage: fibres actually within +-max(1.5", 1.5 sigma) of the strip centre
            nwin = int(round(2 * max(1.5, 1.5 * sg) / drho)) | 1
            Nw = uniform_filter1d(N, nwin, axis=0, mode="constant") * nwin
            covd = Nw >= min_fib - 1e-6
            snr = np.where(covd, num / np.sqrt(np.maximum(Ng2, 1e-12)), 0.0)
            n = covd.sum(1)
            if combine == "trim":
                tot = np.where(covd, snr, 0.0).sum(1)
                hi = np.where(covd, snr, -np.inf).max(1)
                lo = np.where(covd, snr, np.inf).min(1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    raw[sg][k] = np.where(n >= 3, (tot - hi - lo) / np.sqrt(np.maximum(n - 2, 1)), 0.0)
            else:
                raw[sg][k] = np.clip(snr, -cap, cap).sum(1)
            cov[sg][k] = n
            det[sg][k] = (snr > 2).sum(1)
    sig = np.full(shape, -np.inf)
    sbest = np.zeros(shape)
    ndet = np.zeros(shape, np.int16)
    ncov = np.zeros(shape, np.int16)
    for sg in sigmas:
        good = cov[sg] >= min_ifu
        m = np.where(good, raw[sg], np.nan)
        with np.errstate(all="ignore"):
            med = np.nanmedian(m, 1, keepdims=True)
            mad = 1.4826 * np.nanmedian(np.abs(m - med), 1, keepdims=True)
        floor = np.nanmedian(mad)
        mad = np.where(np.isfinite(mad), np.maximum(mad, 0.5 * floor), floor)
        sgn = np.where(good, (raw[sg] - np.nan_to_num(med)) / mad, -np.inf)
        b = sgn > sig
        sig[b] = sgn[b]
        sbest[b] = sg
        ndet[b] = det[sg][b]
        ncov[b] = cov[sg][b]
    # 'width' kept for compatibility: an equivalent strip width (~2.5 sigma)
    return dict(sig=sig, width=2.5 * sbest, sigma=sbest, ndet=ndet, ncov=ncov,
                theta=np.rad2deg(th), rho=-rmax + drho * (np.arange(nr) + 0.5), drho=drho)


def find_peaks(res, threshold=5.0, nmax=10, excl_deg=2.0, excl_rho=20.0):
    """Greedy non-maximum suppression in (theta, rho); theta wraps at 180."""
    sig = res["sig"].copy()
    th, rho = res["theta"], res["rho"]
    dth = th[1] - th[0]
    kd = int(round(excl_deg / dth))
    rd = int(round(excl_rho / res["drho"]))
    out = []
    for _ in range(nmax):
        k, r = np.unravel_index(np.argmax(sig), sig.shape)
        v = sig[k, r]
        if not np.isfinite(v) or v < threshold:
            break
        out.append(dict(theta=float(th[k]), rho=float(rho[r]), sig=float(v),
                        width=float(res["width"][k, r]), sigma=float(res["sigma"][k, r]),
                        ndet=int(res["ndet"][k, r]), ncov=int(res["ncov"][k, r])))
        ks = np.arange(k - kd, k + kd + 1) % len(th)
        sig[np.ix_(ks, np.arange(max(0, r - rd), min(sig.shape[1], r + rd + 1)))] = -np.inf
        rr = sig.shape[1] - 1 - r   # (theta, rho) == (theta + 180, -rho)
        if k < kd or k >= len(th) - kd:
            sig[np.ix_(ks, np.arange(max(0, rr - rd), min(sig.shape[1], rr + rd + 1)))] = -np.inf
    return out
