"""
Full-focal-plane fit of one streak in one exposure.

Model for the band-flux residual r_i of fibre i, in IFU k:

    r_i = A_k * g(d_i; sigma) + c_k

d_i   : perpendicular distance of the fibre centre from the line
          x cos(theta) + y sin(theta) = rho   (tangent plane, arcsec)
g     : cross-track profile seen by a 1.5"-diameter fibre: a Gaussian of
          width sigma (unit integral across the track) convolved with the
          fibre's chord. Units arcsec, so A is a line density:
          f_lambda per arcsec of trail (1e-17 erg/s/cm^2/A per arcsec).
A_k   : amplitude per IFU crossed (brightness may change along the track)
c_k   : local background per IFU crossing

theta, rho, ln(sigma) are fitted (Nelder-Mead); A_k, c_k are linear.
Robustness, all tested on real exposures (see validation/):
  * fibres start excluded if |z| > zclip, unless they lie on the track
    with z > 0 (so a bright streak is not clipped away); afterwards fibres
    are clipped against the model
  * the overall amplitude is a Huber mean of the per-IFU amplitudes, so a
    star or galaxy under the track spoils one IFU, not the line
  * the S/N is rescaled by the spread of the same estimator on parallel
    lines elsewhere in the exposure (null_scale)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

FIBER_RADIUS = 0.75   # arcsec
_U = np.linspace(-FIBER_RADIUS, FIBER_RADIUS, 31)
_CHORD = 2.0 * np.sqrt(np.clip(FIBER_RADIUS ** 2 - _U ** 2, 0, None))
_DU = _U[1] - _U[0]
HUBER_C = 1.5
HUBER_EFF = 0.964   # Gaussian efficiency of the Huber mean at c = 1.5


def fiber_profile(d, sigma):
    """g(d): integral over the fibre disk of a unit-integral Gaussian line."""
    d = np.asarray(d, float)
    sigma = max(float(sigma), 0.05)
    k = np.exp(-0.5 * ((d[..., None] - _U) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
    return (k * _CHORD).sum(-1) * _DU


def _geometry(x, y, theta_deg, rho):
    t = np.deg2rad(theta_deg)
    d = x * np.cos(t) + y * np.sin(t) - rho
    along = -x * np.sin(t) + y * np.cos(t)
    return d, along


def _ifu_solve(r, s, g, grp, ngrp, min_on=3, gfrac=0.3):
    """Per-group WLS of r = A g + c. Returns chi2, A, eA, c, valid mask.
    A group is valid if it has >= min_on fibres with g > gfrac * max(g)."""
    w = 1.0 / s ** 2
    bc = lambda v: np.bincount(grp, weights=v, minlength=ngrp)
    Sgg, Sg, S1 = bc(w * g * g), bc(w * g), bc(w)
    Sgr, Sr = bc(w * g * r), bc(w * r)
    non = np.bincount(grp, weights=(g > gfrac * max(g.max(), 1e-12)).astype(float), minlength=ngrp)
    det = Sgg * S1 - Sg ** 2
    valid = (non >= min_on) & (det > 1e-12 * np.maximum(Sgg * S1, 1e-30))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        A = np.where(valid, (S1 * Sgr - Sg * Sr) / det, 0.0)
        c = np.where(valid, (Sgg * Sr - Sg * Sgr) / det, np.where(S1 > 0, Sr / np.maximum(S1, 1e-30), 0.0))
        eA = np.where(valid, np.sqrt(S1 / det), np.inf)
    model = A[grp] * g + c[grp]
    chi2 = float((w * (r - model) ** 2).sum())
    return chi2, A, eA, c, valid


def huber_mean(A, eA, c=HUBER_C, n_iter=30):
    """Huber M-estimate of a common amplitude from per-IFU values with errors."""
    A, eA = np.asarray(A, float), np.asarray(eA, float)
    w = 1.0 / eA ** 2
    if len(A) == 0:
        return np.nan, np.nan
    mu = np.median(A)
    for _ in range(n_iter):
        t = (A - mu) / eA
        ww = w * np.minimum(1.0, c / np.maximum(np.abs(t), 1e-12))
        mu_new = (ww * A).sum() / ww.sum()
        if abs(mu_new - mu) < 1e-6 * (abs(mu) + 1e-12):
            mu = mu_new
            break
        mu = mu_new
    err = 1.0 / np.sqrt(w.sum()) / np.sqrt(HUBER_EFF)
    return float(mu), float(err)


def _initial_keep(z, d, sigma, zclip):
    on = np.abs(d) < max(2.0, 2.5 * sigma)
    return (np.abs(z) < zclip) | (on & (z > 0))


def robust_line_amplitude(x, y, r, s, ifu, theta, rho, sigma, halfwidth=30.0,
                          zclip=4.0, clip=4.0, n_iter=2):
    """Huber-combined amplitude (and error) of a fixed line, with the same
    clipping as the fit. Used for the null calibration and other exposures."""
    d, _ = _geometry(x, y, theta, rho)
    sel = np.abs(d) < halfwidth
    if sel.sum() < 10:
        return np.nan, np.nan, 0
    d, rr, ss, ff = d[sel], r[sel], s[sel], ifu[sel]
    g = fiber_profile(d, sigma)
    keep = _initial_keep(rr / ss, d, sigma, zclip)
    uf, grp = np.unique(ff, return_inverse=True)
    for _ in range(n_iter):
        _, A, eA, c, v = _ifu_solve(rr[keep], ss[keep], g[keep], grp[keep], len(uf))
        model = A[grp] * g + c[grp]
        keep = np.abs(rr - model) < clip * ss
    _, A, eA, c, v = _ifu_solve(rr[keep], ss[keep], g[keep], grp[keep], len(uf))
    if v.sum() < 3:
        return np.nan, np.nan, int(v.sum())
    mu, err = huber_mean(A[v], eA[v])
    return mu, err, int(v.sum())


def fit_streak(x, y, r, s, ifu, theta0, rho0, sigma0=1.5, halfwidth=None,
               zclip=4.0, clip=4.0, n_iter=4, sigma_bounds=(0.3, 25.0)):
    """Fit one straight streak across the whole focal plane of one exposure.
    x, y, r, s, ifu: per-fibre arrays (r residual flux, s noise)."""
    if halfwidth is None:
        halfwidth = max(30.0, 6 * sigma0 + 15.0)
    d0, _ = _geometry(x, y, theta0, rho0)
    sel = np.abs(d0) < halfwidth
    xs, ys, rs, ss, fs = x[sel], y[sel], r[sel], s[sel], ifu[sel]
    uf, grp_all = np.unique(fs, return_inverse=True)
    keep = _initial_keep(rs / ss, d0[sel], sigma0, zclip)
    p0 = np.array([theta0, rho0, np.log(sigma0)])

    def objective(p, keep):
        th, rh, ls = p
        sg = np.exp(ls)
        if not (sigma_bounds[0] <= sg <= sigma_bounds[1]):
            return 1e30
        d, _ = _geometry(xs[keep], ys[keep], th, rh)
        g = fiber_profile(d, sg)
        return _ifu_solve(rs[keep], ss[keep], g, grp_all[keep], len(uf))[0]

    res = None
    for _ in range(n_iter):
        simplex = np.array([p0, p0 + [0.3, 0, 0], p0 + [0, 2.0, 0], p0 + [0, 0, 0.5]])
        res = minimize(objective, p0, args=(keep,), method="Nelder-Mead",
                       options=dict(initial_simplex=simplex, xatol=1e-4, fatol=1e-3, maxiter=2000))
        p0 = res.x
        d, _ = _geometry(xs, ys, p0[0], p0[1])
        g = fiber_profile(d, np.exp(p0[2]))
        _, A, eA, c, v = _ifu_solve(rs[keep], ss[keep], g[keep], grp_all[keep], len(uf))
        new_keep = np.abs(rs - (A[grp_all] * g + c[grp_all])) < clip * ss
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    th, rh, ls = p0
    sg = float(np.exp(ls))
    d, along = _geometry(xs, ys, th, rh)
    g = fiber_profile(d, sg)
    chi2, A, eA, c, v = _ifu_solve(rs[keep], ss[keep], g[keep], grp_all[keep], len(uf))
    nk = int(keep.sum())
    dof = max(1, nk - 2 * int(v.sum()) - 3)
    mu, err = huber_mean(A[v], eA[v]) if v.sum() else (np.nan, np.nan)

    # numerical Hessian of chi2/2 in (theta[deg], rho["], ln sigma)
    steps = np.array([0.02, 0.2, 0.05])
    H = np.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            ei, ej = np.eye(3)[i] * steps[i], np.eye(3)[j] * steps[j]
            f = [objective(p0 + a * ei + b * ej, keep) for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
            H[i, j] = H[j, i] = 0.5 * (f[0] - f[1] - f[2] + f[3]) / (4 * steps[i] * steps[j])
    try:
        cov = np.linalg.inv(H) * max(1.0, chi2 / dof)
        perr = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        cov, perr = np.full((3, 3), np.nan), np.full(3, np.nan)

    on = np.abs(d) < max(1.5, 2.0 * sg)
    seg = []
    for k, u in enumerate(uf):
        m = grp_all == k
        mo = m & on & keep
        tt = along[m]
        seg.append(dict(ifu=u, A=float(A[k]), eA=float(eA[k]) if v[k] else np.inf,
                        n_on=int(mo.sum()) if v[k] else 0,
                        n_side=int(min((mo & (d < 0)).sum(), (mo & (d > 0)).sum())) if v[k] else 0,
                        t_min=float(tt.min()), t_max=float(tt.max()),
                        t_mid=float(np.median(along[mo])) if mo.any() else float(np.median(tt))))
    seg.sort(key=lambda q: q["t_mid"])
    return dict(theta=float(th), rho=float(rh), sigma=sg, theta_err=float(perr[0]),
                rho_err=float(perr[1]), lnsigma_err=float(perr[2]), cov=cov,
                chi2=float(chi2), dof=int(dof), n_fib=nk, n_clipped=int((~keep).sum()),
                A_line=mu, A_line_err=err, snr=float(mu / err) if err and err > 0 else 0.0,
                n_ifu_valid=int(v.sum()), segments=seg, converged=bool(res.success))


def extent(fit, snr_seg=2.5, min_on=3, scale=1.0, min_on_det=3, min_side_det=0):
    """Along-track extent of the detected streak, at IFU resolution.

    covered  : IFUs crossed with >= min_on fibres on the track
    detected : covered IFUs with A / (eA * scale) >= snr_seg and at least
               min_on_det fibres on the track (an IFU the line only grazes
               at a corner cannot count as a detection on a few fibres), and
               at least min_side_det of them on each side of the centre line
               (the line must pass through the IFU, not run along its edge
               with only the wing of a wide profile touching the outer fibres)
    """
    seg = [q for q in fit["segments"] if q["n_on"] >= min_on and np.isfinite(q["eA"])]
    if not seg:
        return None
    det = [q["A"] / (q["eA"] * scale) >= snr_seg and q["n_on"] >= min_on_det
           and q.get("n_side", min_side_det) >= min_side_det for q in seg]
    if not any(det):
        return dict(n_cov=len(seg), n_det=0)
    i0 = det.index(True)
    i1 = len(det) - 1 - det[::-1].index(True)
    return dict(
        n_cov=len(seg), n_det=int(sum(det)), frac_det_within=float(np.mean(det[i0:i1 + 1])),
        t_start=seg[i0]["t_min"], t_end=seg[i1]["t_max"],
        t_cov_start=seg[0]["t_min"], t_cov_end=seg[-1]["t_max"],
        reaches_start=bool(i0 <= 0), reaches_end=bool(i1 >= len(seg) - 1),
        full_crossing=bool(i0 <= 0 and i1 >= len(seg) - 1),
    )


def null_scale(x, y, r, s, ifu, theta, sigma, rho_det, exclude=40.0, step=15.0):
    """Robust spread of the line S/N (same estimator as the fit) over parallel
    lines away from the detection(s). S/N and errors are divided by this."""
    t = np.deg2rad(theta)
    proj = x * np.cos(t) + y * np.sin(t)
    rmin, rmax = np.percentile(proj, [1, 99])
    rho_det = np.atleast_1d(rho_det)
    vals = []
    for rh in np.arange(rmin, rmax, step):
        if np.min(np.abs(rh - rho_det)) < exclude:
            continue
        mu, err, nv = robust_line_amplitude(x, y, r, s, ifu, theta, rh, sigma)
        if np.isfinite(mu) and nv >= 3:
            vals.append(mu / err)
    vals = np.array(vals)
    if len(vals) < 10:
        return 1.0, len(vals)
    med = np.median(vals)
    return float(max(1.0, 1.4826 * np.median(np.abs(vals - med)))), len(vals)


def drop_brightest_ratio(x, y, r, s, ifu, fit):
    """Robustness of a detection to its brightest fibres: the line amplitude
    (same Huber estimator as the fit, fixed geometry) after removing, in each
    IFU, the on-track fibre with the highest S/N, divided by the amplitude with
    all fibres. A trail spread over many fibres gives ~0.9-1; a line drawn
    through a few unrelated bright fibres drops well below that."""
    th, rh, sg = fit["theta"], fit["rho"], fit["sigma"]
    d, _ = _geometry(x, y, th, rh)
    on = np.abs(d) < max(1.5, 2.0 * sg)
    keep = np.ones(len(r), bool)
    for u in np.unique(ifu[on]):
        m = np.where(on & (ifu == u))[0]
        keep[m[np.argmax(r[m] / s[m])]] = False
    a0, _, _ = robust_line_amplitude(x, y, r, s, ifu, th, rh, sg)
    a1, _, _ = robust_line_amplitude(x[keep], y[keep], r[keep], s[keep], ifu[keep], th, rh, sg)
    if not (np.isfinite(a0) and a0 > 0 and np.isfinite(a1)):
        return np.nan
    return float(a1 / a0)


def detected_ifus(fit, scale, min_on=8, min_side=3, snr_seg=2.5):
    """IFUs counted as detected by extent() (same rules)."""
    return [q["ifu"] for q in fit["segments"]
            if np.isfinite(q["eA"]) and q["A"] / (q["eA"] * scale) >= snr_seg
            and q["n_on"] >= min_on and q.get("n_side", min_side) >= min_side]


def edge_fraction(x, y, ifu, edge, fit, ifus):
    """Median, over the detected IFUs, of the fraction of on-track fibres that
    lie along ONE outer edge of the IFU (the edge with most of them). A line
    running along the edge of a column of IFUs is made mostly of one edge's
    fibres; a trail crossing an IFU, even near a corner, touches an edge only
    where it enters and leaves, and through two different edges."""
    if edge is None or not ifus:
        return np.nan
    d, _ = _geometry(x, y, fit["theta"], fit["rho"])
    on = np.abs(d) < max(1.5, 2.0 * fit["sigma"])
    fr = []
    for u in ifus:
        e = edge[on & (ifu == u)]
        if len(e):
            fr.append(max(np.sum(e == c) for c in (1, 2, 3, 4)) / len(e))
    return float(np.median(fr)) if fr else np.nan


def snr_without_best_ifu(fit, scale, ext=None):
    """Calibrated S/N of the Huber-combined amplitude with the IFU of highest
    S/N left out: a real trail keeps most of its S/N, a line made by one bright
    IFU does not. Only IFUs within the detected extent are used, so a streak
    that ends in the field (a meteor, a satellite entering shadow) is not
    diluted by the dark IFUs beyond its end."""
    seg = [q for q in fit["segments"] if np.isfinite(q["eA"]) and q["eA"] > 0]
    if ext is not None and "t_start" in ext:
        seg = [q for q in seg if ext["t_start"] <= q["t_mid"] <= ext["t_end"]]
    if len(seg) < 3:
        return np.nan
    A = np.array([q["A"] for q in seg]); eA = np.array([q["eA"] for q in seg])
    keep = np.ones(len(A), bool); keep[np.argmax(A / eA)] = False
    mu, err = huber_mean(A[keep], eA[keep])
    return float(mu / err / scale) if err and err > 0 else np.nan
