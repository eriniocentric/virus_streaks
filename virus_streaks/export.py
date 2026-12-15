"""Export detected streaks as hetdex_api mask files.

hetdex_api (hetdex_api/mask.py, survey.py FiberIndex.get_satellite_flag /
get_meteor_flag) masks a streak as a straight line in (RA, Dec), in degrees,
and flags every fibre within a fixed distance of it:

  satellite_tracks.txt   no header; columns  shotid expnum slope intercept
                         Dec = intercept + slope * RA         (masked +/- 6")
  meteor.txt             header 'shotid a b'
                         Dec = a + b * RA                     (masked +/- 12")

and the per-pixel CALFIB_DQ bitmask uses METEOR = 64 and SATELLITE = 1024.

The line is taken through the two ends of the fitted track's fibre coverage.
Over the VIRUS field it stays within ~1" of the fitted great circle. A line is
the whole track: where a streak ends inside the field (meteor, satellite
entering shadow) the mask still covers the full chord, which is conservative.

streak_masks.txt adds, per streak, the half-width we recommend masking
(max(hetdex default, 1.5 x fitted FWHM)), the class, S/N and the detected
end points, for anyone who wants more than the hetdex_api defaults.
"""
from __future__ import annotations

import numpy as np

SAT_HALFWIDTH = 6.0      # arcsec, hetdex_api default for satellites
MET_HALFWIDTH = 12.0     # arcsec, hetdex_api default for meteors
CALFIB_DQ_METEOR = 64
CALFIB_DQ_SATELLITE = 1024


def _unwrap(ra, ref):
    return ref + ((np.asarray(ra, float) - ref + 180.0) % 360.0) - 180.0


def streak_lines(cat):
    """Per-row (slope, intercept) of Dec = intercept + slope * RA [deg]."""
    ref = np.asarray(cat["ra_mid"], float)
    ra1, ra2 = _unwrap(cat["ra_cov_start"], ref), _unwrap(cat["ra_cov_end"], ref)
    de1, de2 = np.asarray(cat["dec_cov_start"], float), np.asarray(cat["dec_cov_end"], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (de2 - de1) / (ra2 - ra1)
    slope = np.where(np.isfinite(slope), slope, np.sign(de2 - de1) * 1e9)   # exactly N-S: very steep
    return slope, de1 - slope * ra1


def write_hetdex_masks(cat, outdir):
    """Write satellite_tracks.txt, meteor.txt and streak_masks.txt. Returns paths."""
    import os
    slope, icpt = streak_lines(cat)
    cls = np.array([str(c) for c in cat["cls"]])
    met = cls == "meteor"
    fwhm = np.asarray(cat["fwhm_w"], float)
    half = np.where(met, np.maximum(MET_HALFWIDTH, 1.5 * fwhm), np.maximum(SAT_HALFWIDTH, 1.5 * fwhm))
    p_sat = os.path.join(outdir, "satellite_tracks.txt")
    p_met = os.path.join(outdir, "meteor.txt")
    p_all = os.path.join(outdir, "streak_masks.txt")
    with open(p_sat, "w") as fh:
        for i in np.flatnonzero(~met):
            fh.write(f"{int(cat['shotid'][i])} {int(cat['expnum'][i])} {slope[i]:.10f} {icpt[i]:.10f}\n")
    with open(p_met, "w") as fh:
        fh.write("shotid a b\n")
        for i in np.flatnonzero(met):
            fh.write(f"{int(cat['shotid'][i])} {icpt[i]:.10f} {slope[i]:.10f}\n")
    with open(p_all, "w") as fh:
        fh.write("# Dec = intercept + slope*RA [deg]; halfwidth = arcsec to mask either side; "
                 "dq_bit = CALFIB_DQ bit (64 METEOR, 1024 SATELLITE)\n")
        fh.write("shotid expnum streak slope intercept halfwidth dq_bit cls snr det_band "
                 "ra_start dec_start ra_end dec_end full_crossing\n")
        for i in range(len(cat)):
            fh.write(f"{int(cat['shotid'][i])} {int(cat['expnum'][i])} {int(cat['streak_in_exp'][i])} "
                     f"{slope[i]:.10f} {icpt[i]:.10f} {half[i]:.1f} "
                     f"{CALFIB_DQ_METEOR if met[i] else CALFIB_DQ_SATELLITE} {cls[i]} {float(cat['snr'][i]):.1f} "
                     f"{str(cat['det_band'][i]) if 'det_band' in cat.colnames else 'broad'} "
                     f"{float(cat['ra_start'][i]):.6f} {float(cat['dec_start'][i]):.6f} "
                     f"{float(cat['ra_end'][i]):.6f} {float(cat['dec_end'][i]):.6f} {int(bool(cat['full_crossing'][i]))}\n")
    return p_sat, p_met, p_all
