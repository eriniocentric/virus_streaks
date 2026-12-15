"""
Run the detector on one shot: per exposure, search the whole focal plane for
straight streaks, fit each, extract and classify its spectrum.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace

import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

from . import __version__
from .io import read_shot, inverse_tangent_plane, WAVE
from .prep import residual_map
from .search import line_search, find_peaks
from .fit import (fit_streak, extent, robust_line_amplitude, null_scale, _geometry, drop_brightest_ratio,
                  detected_ifus, edge_fraction, snr_without_best_ifu)
from .spectra import extract_spectrum
from .classify import classify, METEOR_LINES

LAMBDA_EFF = 4500.0   # A, for the band-mean AB magnitude


@dataclass
class Config:
    band: str = "broad"
    band_range: tuple = (3550.0, 5450.0)
    meteor_search: bool = True       # second search on the meteor emission-line windows only
                                     # (Fe I, Ca II H&K, Mg b...): S/N 7.9 -> 14.9 on the 20240311v024 meteor
    sky: str = "calfib"              # spectra used to DETECT: local sky subtraction (lower line noise)
    measure_sky: str = "calfib_ffsky"    # spectra used to MEASURE brightness and the spectrum: full-frame
                                         # sky (local sky subtraction removes part of faint/wide trails)
    dq_mask: int = 0xFFFF & ~(0x100 | 0x40 | 0x400)   # CalfibDQ (hetdex_api CALFIB_DQ) bits that mark a pixel
                                     # bad: all but THROUGHPUT (256, a whole-shot flag), METEOR (64) and
                                     # SATELLITE (1024) -- masking those would hide the streaks themselves
    amp_flag: bool = True            # drop amplifiers flagged bad (flag == 0) in /AmpStats
    hough_threshold: float = 4.0     # candidate significance (per-angle null)
    snr_min: float = 7.0             # empirical line S/N (fit S/N / null scale) to accept
    min_ifu_det: int = 3             # IFUs along the track with A/eA >= 2.5
    min_frac_det: float = 0.5        # detected fraction of IFUs within the extent
    max_streaks_per_exp: int = 6
    max_candidates: int = 12         # peaks passed to the fit per search
    mask_halfwidth: float = 8.0      # arcsec masked around an accepted streak (plus 4 sigma)
    other_exp_ratio_max: float = 0.5 # flag if also present in another exposure
    sigmas: tuple = (1.0, 2.0, 4.0, 8.0)   # trail widths searched (Gaussian sigma, arcsec)
    search_modes: tuple = ("clip", "drop") # bright-fibre handling; significance = max over modes
    search_min_ifu: int = 4          # IFUs a line must cross to be scored (short chords at the field edge)
    min_fib_ifu: int = 8             # on-track fibres an IFU needs to count as detected (stops corner-grazing lines)
    min_side_fib: int = 3            # on-track fibres needed on EACH side of the centre line in a detected IFU
    sigma_bounds: tuple = (0.5, 10.2)    # allowed trail sigma (arcsec): FWHM 1.2-24" (seeing to defocused LEO / meteors)
    max_edge_frac: float = 0.5       # reject if most on-track fibres in the detected IFUs are IFU-edge fibres
    min_snr_loo: float = 5.0         # calibrated S/N needed with the strongest IFU left out
    width_limit_cut: bool = True     # reject fits whose width hits sigma_bounds, unless classified meteor
    min_drop_ratio: float = 0.0      # cut on drop_ratio (off: costs completeness, recorded in the catalog instead)
    spectra: bool = True


def ab_mag_per_arcsec(A):
    """AB magnitude of a line density A (1e-17 erg/s/cm^2/A per arcsec), at
    LAMBDA_EFF. Object magnitude = this - 2.5 log10(rate["/s] * exptime[s])."""
    fnu = A * 1e-17 * LAMBDA_EFF ** 2 / 2.998e18
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(A > 0, -2.5 * np.log10(fnu) - 48.6, np.nan)


def _endpoints(sd, th, rh, t0, t1):
    t = np.deg2rad(th)
    p0 = (rh * np.cos(t) - t0 * np.sin(t), rh * np.sin(t) + t0 * np.cos(t))
    p1 = (rh * np.cos(t) - t1 * np.sin(t), rh * np.sin(t) + t1 * np.cos(t))
    ra0, de0 = inverse_tangent_plane(p0[0], p0[1], sd.ra0, sd.dec0)
    ra1, de1 = inverse_tangent_plane(p1[0], p1[1], sd.ra0, sd.dec0)
    return float(ra0), float(de0), float(ra1), float(de1)


def detect_exposure(sd, expnum, cfg, use_difference=None, flux_override=None):
    """Detections in one exposure. flux_override: replacement band-flux array
    (validation fast path)."""
    if flux_override is not None:
        saved = sd.flux[cfg.band]
        sd.flux[cfg.band] = flux_override
    try:
        rm = residual_map(sd, expnum, cfg.band, use_difference)
    finally:
        if flux_override is not None:
            sd.flux[cfg.band] = saved
    idx = rm["idx"]
    if len(idx) < 100:   # nothing usable left in this exposure (masks)
        print(f"{sd.datevobs} exp{expnum}: only {len(idx)} usable fibres, skipped")
        return []
    x, y, ifu = sd.x[idx], sd.y[idx], sd.ifu[idx]
    edge = sd.edge[idx] if sd.edge is not None else None
    z, r, s = rm["z"].copy(), rm["r"].copy(), rm["s"].copy()
    out = []
    tried = []
    for _ in range(cfg.max_streaks_per_exp):
        res = None
        for zm in cfg.search_modes:
            r_ = line_search(x, y, z, ifu, sigmas=cfg.sigmas, zmode=zm, combine="trim",
                             min_ifu=cfg.search_min_ifu)
            if res is None:
                res = r_
            else:
                b = r_["sig"] > res["sig"]
                for key in ("sig", "width", "sigma", "ndet", "ncov"):
                    res[key] = np.where(b, r_[key], res[key])
        peaks = [p for p in find_peaks(res, cfg.hough_threshold, nmax=cfg.max_candidates)
                 if not any(abs(((p["theta"] - q[0]) + 90) % 180 - 90) < 1 and abs(p["rho"] - q[1]) < 10 for q in tried)]
        accepted = None
        for p in peaks:
            tried.append((p["theta"], p["rho"]))
            ft = fit_streak(x, y, r, s, ifu, p["theta"], p["rho"],
                            sigma0=min(max(0.8, p["sigma"]), cfg.sigma_bounds[1]), sigma_bounds=cfg.sigma_bounds)
            if not (ft["A_line"] > 0 and ft["snr"] >= cfg.snr_min):
                continue   # cannot pass once the empirical scale (>= 1) is applied
            scale, n_null = null_scale(x, y, r, s, ifu, ft["theta"], ft["sigma"], ft["rho"])
            ft["noise_scale"], ft["n_null_lines"] = scale, n_null
            ft["snr_emp"] = ft["snr"] / scale
            ex = extent(ft, scale=scale, min_on_det=cfg.min_fib_ifu, min_side_det=cfg.min_side_fib)
            ok = (ex is not None and ex.get("n_det", 0) >= cfg.min_ifu_det
                  and ft["snr_emp"] >= cfg.snr_min
                  and ex.get("frac_det_within", 0) >= cfg.min_frac_det)
            ft["drop_ratio"] = ft["edge_frac"] = ft["snr_loo"] = np.nan
            lo, hi = cfg.sigma_bounds
            ft["width_at_limit"] = bool(ft["sigma"] < lo * 1.05 or ft["sigma"] > hi * 0.97)
            if ok:
                ft["drop_ratio"] = drop_brightest_ratio(x, y, r, s, ifu, ft)
                dets_ifu = detected_ifus(ft, scale, cfg.min_fib_ifu, cfg.min_side_fib)
                ft["edge_frac"] = edge_fraction(x, y, ifu, edge, ft, dets_ifu)
                ft["snr_loo"] = snr_without_best_ifu(ft, scale, ex)
                ok = (not (ft["drop_ratio"] < cfg.min_drop_ratio)
                      and not (ft["edge_frac"] > cfg.max_edge_frac)
                      and not (ft["snr_loo"] < cfg.min_snr_loo))
            if ok:
                accepted = (p, ft, ex)
                break
        if accepted is None:
            break
        p, ft, ex = accepted
        out.append(dict(peak=p, fit=ft, ext=ex, rm=rm))
        d, _ = _geometry(x, y, ft["theta"], ft["rho"])
        msk = np.abs(d) < cfg.mask_halfwidth + 4 * ft["sigma"]
        z[msk] = 0.0
        r[msk] = 0.0
    return out


def run_shot(path, cfg=None, inject=None, verbose=True):
    """Detect, fit, extract and classify streaks in every exposure of a shot.
    Returns (rows, spectra): a list of dicts (one per streak) and a list of
    (A, eA) spectra arrays on io.WAVE."""
    cfg = cfg or Config()
    t0 = time.time()
    bands = {cfg.band: cfg.band_range}
    if cfg.meteor_search:
        bands["meteor"] = [(c - h, c + h) for c, h in METEOR_LINES.values()]
    sd = read_shot(path, bands=bands, sky=cfg.sky, inject=inject,
                   dq_mask=cfg.dq_mask, amp_flag=cfg.amp_flag, extra_skies=(cfg.measure_sky,))
    mband = cfg.band if cfg.measure_sky == cfg.sky else f"{cfg.band}@{cfg.measure_sky}"
    mmaps = {}
    t_read = time.time() - t0
    rows, spectra = [], []
    singles = {}
    for ex in sd.exposures:
        dets = detect_exposure(sd, ex.expnum, cfg)
        for d in dets:
            d["det_band"] = cfg.band
        if cfg.meteor_search:
            for d in detect_exposure(sd, ex.expnum, replace(cfg, band="meteor")):
                d["det_band"] = "meteor"
                dup = [q for q in dets if abs(((d["fit"]["theta"] - q["fit"]["theta"]) + 90) % 180 - 90) < 3.0
                       and abs(d["fit"]["rho"] - q["fit"]["rho"]) < 25]
                if not dup:
                    dets.append(d)
                elif d["fit"]["snr_emp"] > max(q["fit"]["snr_emp"] for q in dup):
                    dets = [q for q in dets if q not in dup] + [d]   # keep the stronger of the two searches
        for k, det in enumerate(dets):
            ft, et, p, rm = det["fit"], det["ext"], det["peak"], det["rm"]
            th, rh = ft["theta"], ft["rho"]
            ra_s, de_s, ra_e, de_e = _endpoints(sd, th, rh, et["t_start"], et["t_end"])
            ra_cs, de_cs, ra_ce, de_ce = _endpoints(sd, th, rh, et["t_cov_start"], et["t_cov_end"])
            tm = 0.5 * (et["t_start"] + et["t_end"])
            ra_m, de_m, _, _ = _endpoints(sd, th, rh, tm, tm)
            c0, c1 = SkyCoord(ra_s * u.deg, de_s * u.deg), SkyCoord(ra_e * u.deg, de_e * u.deg)
            pa = float(c0.position_angle(c1).deg % 180.0)
            length = float(c0.separation(c1).arcsec)
            row = dict(
                shotid=sd.shotid, datevobs=sd.datevobs, field=sd.field, n_exp=sd.n_exp,
                expnum=ex.expnum, streak_in_exp=k + 1, mode=rm["mode"], det_band=det["det_band"],
                mjd_exp_start=ex.mjd, exptime=ex.exptime, timestamp=ex.timestamp,
                theta=th, theta_err=ft["theta_err"] * ft["noise_scale"], rho=rh,
                rho_err=ft["rho_err"] * ft["noise_scale"],
                sigma_w=ft["sigma"], fwhm_w=2.3548 * ft["sigma"],
                pa=pa, pa_err=ft["theta_err"] * ft["noise_scale"],
                ra_start=ra_s, dec_start=de_s, ra_end=ra_e, dec_end=de_e,
                ra_mid=ra_m, dec_mid=de_m, length_arcsec=length,
                ra_cov_start=ra_cs, dec_cov_start=de_cs, ra_cov_end=ra_ce, dec_cov_end=de_ce,
                full_crossing=et["full_crossing"], n_ifu_cov=et["n_cov"], n_ifu_det=et["n_det"],
                hough_sig=p["sig"], snr=ft["snr_emp"], snr_formal=ft["snr"], noise_scale=ft["noise_scale"],
                A_line_detect=ft["A_line"],
                chi2_dof=ft["chi2"] / ft["dof"], n_fib_fit=ft["n_fib"], drop_ratio=ft.get("drop_ratio", np.nan),
                edge_frac=ft.get("edge_frac", np.nan), snr_loo=ft.get("snr_loo", np.nan),
                width_at_limit=ft.get("width_at_limit", False), has_astrometry=sd.has_astrometry,
            )
            # brightness measured on the measurement spectra (full-frame sky), same line and width
            if mband == cfg.band:
                Am, eAm = ft["A_line"], ft["A_line_err"]
            else:
                key = (ex.expnum, rm["mode"])
                if key not in mmaps:
                    mmaps[key] = residual_map(sd, ex.expnum, mband, use_difference=(rm["mode"] == "difference"))
                mm = mmaps[key]
                im = mm["idx"]
                Am, eAm, _ = robust_line_amplitude(sd.x[im], sd.y[im], mm["r"], mm["s"], sd.ifu[im], th, rh, ft["sigma"])
                if not np.isfinite(Am):
                    Am, eAm = ft["A_line"], ft["A_line_err"]
            row.update(A_line=Am, A_line_err=eAm * ft["noise_scale"], mag_per_arcsec=float(ab_mag_per_arcsec(Am)),
                       measure_sky=cfg.measure_sky)
            # present in other exposures? (a real satellite or meteor is in one only)
            ratio = np.nan
            if sd.n_exp > 1:
                rmax_ = 0.0
                for ox in sd.exposures:
                    if ox.expnum == ex.expnum:
                        continue
                    if ox.expnum not in singles:
                        singles[ox.expnum] = residual_map(sd, ox.expnum, cfg.band, use_difference=False)
                    sm = singles[ox.expnum]
                    i2 = sm["idx"]
                    A2, eA2, _ = robust_line_amplitude(sd.x[i2], sd.y[i2], sm["r"], sm["s"], sd.ifu[i2], th, rh, ft["sigma"])
                    if np.isfinite(A2) and A2 / eA2 > 3:
                        rmax_ = max(rmax_, A2 / ft["A_line"])
                ratio = rmax_
            row["other_exp_ratio"] = ratio
            row["flag_static"] = bool(np.isfinite(ratio) and ratio > cfg.other_exp_ratio_max)
            # spectrum + class
            spec = None
            if cfg.spectra:
                spec = extract_spectrum(sd, rm, ft, et, sky=cfg.measure_sky, inject=inject)
            if spec is not None:
                cl = classify(spec["wave"], spec["A"], spec["eA"])
                row.update(cls=cl["label"], n_em_lines=cl.get("n_emission", -1),
                           n_abs_lines=cl.get("n_absorption", -1), em_sum=cl.get("emission_sum", np.nan),
                           abs_sum=cl.get("absorption_sum", np.nan), f_emission=cl.get("f_emission", np.nan),
                           spec_snr=cl.get("cont_snr", np.nan), n_fib_spec=spec["n_fib"])
                spectra.append((spec["A"], spec["eA"]))
            else:
                row.update(cls="no_spectrum", n_em_lines=-1, n_abs_lines=-1, em_sum=np.nan,
                           abs_sum=np.nan, f_emission=np.nan, spec_snr=np.nan, n_fib_spec=0)
                spectra.append((np.full(len(WAVE), np.nan), np.full(len(WAVE), np.nan)))
            if cfg.width_limit_cut and row["width_at_limit"] and row.get("cls") != "meteor":
                spectra.pop()   # width stuck at a fit limit and not a meteor: not a credible trail
                continue
            row["_fit"] = ft
            row["_ext"] = et
            rows.append(row)
    if verbose:
        print(f"{sd.datevobs}: {sd.n_exp} exp, {len(rows)} streak(s); read {t_read:.1f}s, total {time.time()-t0:.1f}s")
    return rows, spectra, sd


def to_hdulist(rows, spectra, cfg=None):
    """FITS: PRIMARY (config) + INFO table + SPECTRA/ERRORS (per arcsec of trail) + WAVE."""
    from astropy.io import fits
    from astropy.table import Table
    cfg = cfg or Config()
    pri = fits.PrimaryHDU()
    pri.header["SOFTWARE"] = ("virus_streaks", "streak detector")
    pri.header["VERSION"] = __version__
    for k, v in asdict(cfg).items():
        pri.header[("C_" + k)[:8].upper()] = str(v)[:60]
    pri.header["FLUXUNIT"] = "1e-17 erg/s/cm2/A per arcsec of trail"
    pri.header["LAMEFF"] = (LAMBDA_EFF, "A, for mag_per_arcsec")
    cols = [k for k in (rows[0].keys() if rows else []) if not k.startswith("_")]
    tab = Table(rows=[[r[c] for c in cols] for r in rows], names=cols) if rows else Table()
    hdus = [pri, fits.BinTableHDU(tab, name="INFO")]
    if rows:
        hdus += [fits.ImageHDU(np.array([s[0] for s in spectra], np.float32), name="SPECTRA"),
                 fits.ImageHDU(np.array([s[1] for s in spectra], np.float32), name="ERRORS")]
    hdus.append(fits.ImageHDU(WAVE.astype(np.float32), name="WAVE"))
    return fits.HDUList(hdus)
