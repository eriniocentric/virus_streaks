"""
Reader for the new-format VIRUS shot H5 files (one file per observation).

Only this module knows the file layout. Everything downstream works on the
plain arrays of a `ShotData` object, so a format change means editing this
file alone.

Layout used (checked on 20240302v008, 20240302v021, 20240304v020):

  /Shot                     1 row; per-exposure arrays of length 3 (expnum,
                            exptime, mjd, relflux_virus); unused slots are 0
  /Data/FiberIndex          one row per fiber per exposure: ra, dec, fpx, fpy,
                            ifux, ifuy, expnum, multiframe, fibnum
  /Data/Fibers              same rows, same order: calfib, calfibe,
                            calfib_ffsky (1036 px, 3470-5540 A, 2 A/px) ...
  /Astrometry/Dithall/expNN per-exposure fiber astrometry incl. timestamp
                            (exposure start, UT, 0.1 s)

calfib units are taken as 1e-17 erg/s/cm^2 per 2 A bin (hetdex_api
convention); FLUX_PER_A converts to per-Angstrom. Confirm for the new release.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import h5py
import numpy as np

WAVE = 3470.0 + 2.0 * np.arange(1036)        # rectified calfib grid (A)
FLUX_PER_A = 0.5                             # calfib per 2 A -> per A
DEFAULT_BANDS = {"broad": (3550.0, 5450.0)}  # detection band(s), Angstrom


def tangent_plane(ra, dec, ra0, dec0):
    """Gnomonic projection about (ra0, dec0). Returns (xi, eta) in arcsec,
    xi to the East, eta to the North. A great circle is a straight line."""
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    a0, d0 = np.deg2rad(ra0), np.deg2rad(dec0)
    cosc = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - a0)
    xi = np.cos(dec) * np.sin(ra - a0) / cosc
    eta = (np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(ra - a0)) / cosc
    return np.rad2deg(xi) * 3600.0, np.rad2deg(eta) * 3600.0


def inverse_tangent_plane(xi, eta, ra0, dec0):
    """Inverse of tangent_plane: (xi, eta) arcsec -> (ra, dec) deg."""
    x = np.deg2rad(np.asarray(xi, float) / 3600.0)
    y = np.deg2rad(np.asarray(eta, float) / 3600.0)
    a0, d0 = np.deg2rad(ra0), np.deg2rad(dec0)
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.arcsin(np.cos(c) * np.sin(d0) + np.where(rho > 0, y * np.sin(c) * np.cos(d0) / rho, 0.0))
        ra = a0 + np.arctan2(x * np.sin(c), rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
    return np.rad2deg(ra) % 360.0, np.rad2deg(dec)


@dataclass
class Exposure:
    expnum: int
    mjd: float            # exposure start (Shot table), UTC MJD
    exptime: float        # s
    relflux: float        # relative throughput (1.0 when not given)
    timestamp: str = ""   # Dithall exposure start string, e.g. 20240304T071041.2


@dataclass
class ShotData:
    path: str
    shotid: int
    datevobs: str
    field: str
    ra0: float
    dec0: float
    pa: float
    fwhm: float
    exposures: list
    # per-fiber arrays (one entry per fiber per exposure; row = H5 row index)
    row: np.ndarray
    expnum: np.ndarray
    ra: np.ndarray
    dec: np.ndarray
    x: np.ndarray          # tangent-plane arcsec (East)
    y: np.ndarray          # tangent-plane arcsec (North)
    ifu: np.ndarray        # specid_ifuslot string
    amp: np.ndarray        # multiframe (unique per amp)
    fibnum: np.ndarray
    ngood: np.ndarray      # good pixels in the detection band
    flux: dict = field(default_factory=dict)   # band -> mean f_lambda (1e-17 cgs / A)
    err: dict = field(default_factory=dict)    # band -> error of that mean
    has_astrometry: bool = True

    @property
    def n_exp(self):
        return len(self.exposures)

    def exposure(self, expnum):
        for e in self.exposures:
            if e.expnum == expnum:
                return e
        raise KeyError(expnum)


def _dec(a):
    return np.char.decode(a.astype("S"), "ascii") if a.dtype.kind == "S" else a


def read_shot(path, bands=None, sky="calfib", chunk=4000, inject=None):
    """Read one shot H5 into a ShotData.

    bands  : dict name -> (wmin, wmax) in Angstrom; each fiber's calibrated
             spectrum is averaged over the band using pixels with calfibe > 0.
    sky    : 'calfib' (local sky subtraction) or 'calfib_ffsky' (full frame).
    inject : optional callable(rows, expnum, x, y, wave) -> array (n, 1036) of
             flux to ADD to the spectra before band averaging (validation only).
    """
    bands = bands or DEFAULT_BANDS
    with h5py.File(path, "r") as f:
        shot = f["Shot"][0]
        nexp_slots = np.atleast_1d(shot["expnum"])
        exps = []
        for k, en in enumerate(nexp_slots):
            if en <= 0:
                continue
            rel = float(np.atleast_1d(shot["relflux_virus"])[k])
            ts = ""
            dname = f"Astrometry/Dithall/exp{int(en):02d}"
            if dname in f:
                t = f[dname].fields(["timestamp"])[0:1]["timestamp"]
                ts = t[0].decode() if len(t) else ""
            exps.append(Exposure(int(en), float(np.atleast_1d(shot["mjd"])[k]),
                                 float(np.atleast_1d(shot["exptime"])[k]),
                                 rel if rel > 0 else 1.0, ts))
        fi = f["Data/FiberIndex"].fields(["ra", "dec", "fpx", "fpy", "expnum", "multiframe", "fibnum"])[:]
        n = len(fi)
        wmask = {b: (WAVE >= lo) & (WAVE <= hi) for b, (lo, hi) in bands.items()}
        flux = {b: np.zeros(n, np.float32) for b in bands}
        err = {b: np.zeros(n, np.float32) for b in bands}
        ngood = np.zeros(n, np.int16)
        first = list(bands)[0]
        x_all = y_all = None
        if inject is not None:
            x_all, y_all = tangent_plane(fi["ra"], fi["dec"], shot["ra"], shot["dec"])
        fib = f["Data/Fibers"]
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            r = fib.fields([sky, "calfibe"])[a:b]
            spec = r[sky].astype(np.float32)
            e = r["calfibe"].astype(np.float32)
            good = e > 0
            if inject is not None:
                rows = np.arange(a, b)
                spec = spec + inject(rows, fi["expnum"][a:b], x_all[a:b], y_all[a:b], WAVE)
            for bn, wm in wmask.items():
                g = good & wm[None, :]
                ng = g.sum(1)
                ngs = np.maximum(ng, 1)
                flux[bn][a:b] = FLUX_PER_A * np.where(g, spec, 0).sum(1) / ngs
                err[bn][a:b] = FLUX_PER_A * np.sqrt(np.where(g, e * e, 0).sum(1)) / ngs
                if bn == first:
                    ngood[a:b] = ng
    ra = fi["ra"].astype(float)
    dec = fi["dec"].astype(float)
    has_ast = bool(np.isfinite(ra).mean() > 0.95)
    if has_ast:
        x, y = tangent_plane(ra, dec, float(shot["ra"]), float(shot["dec"]))
    else:  # fall back to focal-plane coordinates rotated to the sky by the PA
        pa = np.deg2rad(float(shot["pa"]))
        fx, fy = fi["fpx"].astype(float), fi["fpy"].astype(float)
        x = fx * np.cos(pa) - fy * np.sin(pa)
        y = fx * np.sin(pa) + fy * np.cos(pa)
    mf = _dec(fi["multiframe"])
    ifu = np.array([m[6:13] for m in mf])
    return ShotData(
        path=os.path.abspath(path), shotid=int(shot["shotid"]),
        datevobs=shot["datevobs"].decode(), field=shot["field"].decode(),
        ra0=float(shot["ra"]), dec0=float(shot["dec"]), pa=float(shot["pa"]),
        fwhm=float(shot["fwhm_virus"]), exposures=exps,
        row=np.arange(n), expnum=fi["expnum"].astype(int), ra=ra, dec=dec, x=x, y=y,
        ifu=ifu, amp=mf, fibnum=fi["fibnum"].astype(int), ngood=ngood,
        flux=flux, err=err, has_astrometry=has_ast,
    )


def read_spectra(path, rows, sky="calfib", inject=None, expnum=None, x=None, y=None):
    """Spectra (f_lambda per A, 1e-17 cgs) and errors for the given H5 rows."""
    rows = np.asarray(rows)
    order = np.argsort(rows)
    srt = rows[order]
    with h5py.File(path, "r") as f:
        fib = f["Data/Fibers"]
        out = fib.fields([sky, "calfibe"])[srt]   # h5py needs increasing indices
    spec = out[sky].astype(np.float32)
    e = out["calfibe"].astype(np.float32)
    if inject is not None:
        spec = spec + inject(srt, expnum[order], x[order], y[order], WAVE)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    spec, e = spec[inv], e[inv]
    bad = ~(e > 0)
    spec = np.where(bad, np.nan, FLUX_PER_A * spec)
    e = np.where(bad, np.nan, FLUX_PER_A * e)
    return spec, e
