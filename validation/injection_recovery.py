"""
Injection-recovery test: fake streaks added to real exposures, then the
detector is run on that exposure exactly as in production.

Each fake streak is a straight trail (Gaussian profile of width sigma,
convolved with the 1.5" fibre), added to the band fluxes of one exposure
(equivalent to adding a spectrum whose band mean is A). Detection counts if
a detection lies within 1 deg in angle and 10" in offset of the injected line.

    from injection_recovery import run_tasks
    run_tasks([("path/20240302v021.h5", 1, 1.0)], "trials.csv", seed=1)
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from virus_streaks import io as vio, pipeline as vpl, inject as vinj  # noqa: E402

A_GRID = {1.0: [0.004, 0.006, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1],
          4.0: [0.012, 0.018, 0.03, 0.045, 0.06, 0.09, 0.15, 0.3]}


def _match(dets, th, rh):
    for dd in dets:
        ft = dd["fit"]
        dth = ((ft["theta"] - th) + 90) % 180 - 90
        rr = ft["rho"] if abs(ft["theta"] - th) < 90 else -ft["rho"]
        if abs(dth) < 1.0 and abs(rr - rh) < 10.0:
            return dd, dth, rr - rh
    return None


def trial(sd, e, A, sig, th, rh, cfg, trange=(-np.inf, np.inf)):
    st = vinj.FakeStreak(expnum=e, theta=th, rho=rh, A=A, sigma=sig, t_range=trange)
    t0 = time.time()
    dets = vpl.detect_exposure(sd, e, cfg, flux_override=vinj.inject_bandflux(sd, st, cfg.band))
    m = _match(dets, th, rh)
    rec = dict(shot=sd.datevobs, exp=e, mode="difference" if sd.n_exp > 1 else "single",
               exptime=sd.exposure(e).exptime, A_in=A, sigma_in=sig, theta_in=th, rho_in=rh,
               t_end_in=trange[1], n_det=len(dets), detected=m is not None, sec=time.time() - t0)
    if m:
        dd, dth, drh = m
        ft, ex = dd["fit"], dd["ext"]
        sc = ft["noise_scale"]
        segs = [q for q in ft["segments"] if q["n_on"] >= 3 and np.isfinite(q["eA"])]
        rec["drop_ratio"] = ft.get("drop_ratio", np.nan)
        rec["seg_snr"] = ";".join(f"{q['A'] / (q['eA'] * sc):.2f}" for q in segs)
        rec["seg_non"] = ";".join(str(q["n_on"]) for q in segs)
        rec["seg_side"] = ";".join(str(q.get("n_side", -1)) for q in segs)
        rec.update(dtheta=dth, drho=drh, A_out=ft["A_line"], sigma_out=ft["sigma"], snr=ft["snr_emp"],
                   scale=ft["noise_scale"], theta_err=ft["theta_err"] * ft["noise_scale"],
                   rho_err=ft["rho_err"] * ft["noise_scale"], n_ifu_det=ex["n_det"], n_ifu_cov=ex["n_cov"],
                   full=ex["full_crossing"], t_start=ex["t_start"], t_end=ex["t_end"],
                   t_cov_start=ex["t_cov_start"], t_cov_end=ex["t_cov_end"])
    rec["n_false"] = len(dets) - (1 if m else 0)
    return rec


def run_tasks(tasks, out_csv, seed=0, n_geom=3, partial=False):
    """tasks: list of (h5 path, expnum, sigma). Writes out_csv after each task."""
    cfg = vpl.Config(max_streaks_per_exp=1, spectra=False)
    rng = np.random.default_rng(seed)
    cache = {}
    recs = []
    for path, e, sig in tasks:
        if path not in cache:
            cache[path] = vio.read_shot(path, bands={cfg.band: cfg.band_range}, sky=cfg.sky,
                                        dq_mask=cfg.dq_mask, amp_flag=cfg.amp_flag)  # detection only
        sd = cache[path]
        for A in A_GRID[sig]:
            for _ in range(n_geom):
                recs.append(trial(sd, e, A, sig, rng.uniform(0, 180), rng.uniform(-350, 350), cfg))
        if partial:   # streak that stops mid-field (shadow entry / meteor end) at t = 0
            for A in A_GRID[sig][-3:]:
                for _ in range(2):
                    recs.append(trial(sd, e, A, sig, rng.uniform(0, 180), rng.uniform(-250, 250), cfg,
                                      trange=(-np.inf, 0.0)))
        pd.DataFrame(recs).to_csv(out_csv, index=False)
        print(f"{os.path.basename(path)} exp{e} sigma={sig}: {len(recs)} trials so far", flush=True)
    return pd.DataFrame(recs)
