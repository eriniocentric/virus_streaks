# virus_streaks — satellite and meteor streak detector for VIRUS shot H5 files

Built for the new VIRUS reduction (3-dither HETDEX-style shots and single
exposures taken in parallel with HPF/LRS2). Written from scratch: it does not
use hetdex_api, the satellite/meteor flags or masks, earlier track lists or
earlier catalogs.

## How it works

Everything happens **per exposure (dither)**, on the **fibres themselves**
(no interpolation onto an image grid: one dither fills only a third of each
IFU, so an interpolated image is mostly invented).

1. **Read** (`io.py`). Each fibre's calibrated spectrum is averaged over
   3550–5450 Å of `calfib` (local sky subtraction) for detection, skipping
   pixels with `calfibe ≤ 0` or any `CalfibDQ` bit set except bit 8, and
   dropping every fibre of an amplifier whose `/AmpStats` flag is 0 in that
   exposure. Positions come from the
   per-exposure RA/Dec in `Data/FiberIndex` and are projected gnomonically
   about the shot centre. A great circle is a straight line in this
   projection, so a straight-line fit across the whole focal plane is exact
   for a great-circle track. Exposure start (`Shot.mjd`, Dithall timestamp),
   exposure time and relative throughput are read per exposure.
2. **Residual map** (`prep.py`).
   * Shots with ≥2 exposures: each fibre minus the same sky position seen
     in the other exposures (Gaussian-weighted neighbours within 2″, after
     dividing by `relflux_virus`). Sky, stars and galaxies cancel, and a
     streak, present in one dither only, remains.
   * Single exposures: each fibre minus its amp's median.
   * Then: per-amp robust normalisation (1.4826 × MAD), and removal of the
     pattern that repeats in every IFU (median per fibre slot, over IFUs).
3. **Line search** (`search.py`). A Hough-type search over angle θ
   (0.25° steps) and offset ρ (1″ steps), for trail widths σ = 1, 2, 4 and
   8″. For each IFU the line crosses, it computes a Gaussian matched-filter
   S/N, after subtracting a local background measured in bands either side
   of the strip. It then drops the highest and lowest IFU and averages the
   rest (× √n). One star, galaxy or bad amp therefore cannot make a line,
   while a real streak keeps its full S/N. Fibres beyond ±4σ are clipped in
   one pass and dropped in a second, and the better of the two is kept, so
   both bright and faint streaks are found. Significance is measured against
   all well-covered strips **at the same angle**, because noise is
   correlated along fibre rows and so is larger along the IFU-grid axes.
   Up to 12 peaks above 4σ go to the fit, which decides.
4. **Fit** (`fit.py`). For each candidate, a fit across the whole focal
   plane: `r_i = A_k · g(d_i; σ) + c_k`, where `g` is a Gaussian trail
   convolved with the 1.5″ fibre. `A_k` and `c_k` are an amplitude and a
   local background for each IFU crossed (brightness can vary along the
   track). θ, ρ and σ are fitted. Fibres beyond 4σ start excluded, except
   positive ones on the track (so a bright streak is not clipped away); after
   that, fibres are clipped against the model. The streak amplitude is a
   **Huber mean of the per-IFU amplitudes**. Its S/N is then **calibrated
   empirically**: the same estimator is applied to parallel lines across the
   rest of the exposure, and the S/N and errors are scaled by their spread
   (median 1.6, range 1–4.5 on the sample shots).
5. **Accept** if calibrated S/N ≥ 7, ≥ 3 IFUs along the track detected at
   ≥ 2.5σ with ≥ 8 fibres on the track each, at least 3 of them on each side
   of the centre line, and ≥ 50% of IFUs within the detected extent
   detected. The fitted trail FWHM is limited to 1.2–24″. These stop lines
   that only graze the same corner of a row of IFUs or run along the outer
   edge of a column of IFUs, where a few bright edge fibres or unrelated
   sources can add up to a "streak". Three further cuts (2026-12-15):
   * `edge_frac` ≤ 0.5: in the detected IFUs, at most half the on-track
     fibres may lie along one outer edge of the IFU (lines running along IFU
     columns 413_028…027_098 and 424_039…423_089 kept appearing; real
     satellites score 0.09–0.31, those lines 0.74);
   * `snr_loo` ≥ 5: calibrated S/N with the strongest IFU of the detected
     extent left out (stops lines made by one bright IFU);
   * a fit whose width ends at a limit is dropped unless its spectrum is
     classified `meteor` (`width_at_limit`).
   **Meteor search**: the whole search is repeated on a band made only of
   the meteor emission-line windows (Fe I, Mg I, Ca II H&K, Mg b; ~140 Å),
   where a meteor's light is concentrated (20240311v024: S/N 7.9 → 14.9).
   Duplicates of the same line keep the stronger detection; `det_band` says
   which search found it. Accepted
   streaks are masked, and the search repeats (up to 6 per exposure).
6. **Brightness**: `A_line` (and `mag_per_arcsec`) is refitted on
   `calfib_ffsky` with the detected line and width held fixed, because local
   sky subtraction removes part of a faint or wide trail. The `calfib` value
   is kept as `A_line_detect`.
7. **Extent**: first and last detected IFU along the track. `full_crossing`
   means the streak spans the whole covered chord. A streak that ends inside
   the field (shadow entry, end of a meteor) is resolved to one IFU (~50″).
8. **Single-dither check** (≥2 exposures): the same line is measured in the
   other exposures; `flag_static` is set if it is there at more than half the
   brightness.
9. **Spectrum** (`spectra.py`), from `calfib_ffsky`: a profile-weighted sum over on-track fibres,
   minus the background at each fibre. That background is the other dithers
   at the same position, or (single exposure) the off-track fibres of the
   same IFU.
10. **Classify** (`classify.py`), with no template: the residual from a smooth
   continuum, measured at fixed lines. Ca II H&K, Mg I b, Ca I 4227 and Fe I
   lines are **emission** in meteors and **absorption** in reflected
   sunlight, and the G band, Hγ and Hβ add further absorption checks. Labels:
   `meteor`, `satellite`, `satellite?` (bright continuum, no lines either
   way) and `unclassified`.

**Run time.** Each exposure is searched separately, twice (broad band and
meteor lines): about 45–60 s per exposure, so about 2 minutes for a
3-dither shot (one core). `Config(meteor_search=False)` halves it. Most of it is the
line search (~720 angles × 4 widths × 2 bright-fibre passes) and the fit and
S/N calibration of each candidate; reading and spectra take a few seconds.

## Install and run on a remote machine (e.g. TACC)

Needs Python ≥ 3.9 with numpy, scipy, PyTables (`tables`), astropy and matplotlib (pandas only
for the validation scripts). No hetdex_api.

```bash
git clone https://github.com/eriniocentric/virus_streaks.git
cd virus_streaks                             # (or: tar xzf virus_streaks_v0.1.tar.gz; cd virus_streaks)
python -m venv ~/venvs/streaks && source ~/venvs/streaks/bin/activate   # or use a conda env
pip install -r requirements.txt
python run_streaks.py --help
```

One node, all shots in a folder:

```bash
python run_streaks.py /path/to/release/*.h5 --outdir $SCRATCH/streaks_out --nproc 8 --plots
```

Many shots, as a Slurm array (edit the paths and the partition/account lines in
`run_streaks.slurm` first):

```bash
ls /path/to/release/*.h5 > shots.txt
mkdir -p logs && sbatch run_streaks.slurm
# when every task has finished:
python run_streaks.py --merge-only $SCRATCH/virus_streaks_out
```

Each shot writes `<datevobs>_streaks.fits` (written even when nothing is
found, so finished shots are skipped on a rerun; use `--redo` to force) and,
with `--plots`, one PNG per streak. A failure writes `<datevobs>_ERROR.txt`
and the run continues. `--merge-only` collects all INFO tables into
`streaks_catalog.fits`.

From Python or a notebook:

```python
import sys; sys.path.insert(0, ".../virus_streaks")
from virus_streaks.pipeline import Config, run_shot, to_hdulist
rows, spectra, sd = run_shot("20240304v020.h5", Config())
to_hdulist(rows, spectra).writeto("20240304v020_streaks.fits")
```

Timing on a laptop: about 20 s per exposure, almost all of it in the line
search (two passes × four widths). Reading a shot takes 2–6 s.

## Output (`INFO` table, one row per streak)

| column | meaning |
|---|---|
| shotid, datevobs, field, n_exp, expnum, streak_in_exp | identity |
| mode | `difference` (≥2 exposures) or `single` |
| mjd_exp_start, exptime, timestamp | exposure start (UTC MJD), length (s), Dithall start string |
| theta, rho (+_err) | line `x cosθ + y sinθ = ρ` in the tangent plane about the shot centre (″, x = East) |
| pa, pa_err | position angle E of N (0–180°) between the detected ends, spherical |
| ra/dec_start, ra/dec_end, ra/dec_mid, length_arcsec | detected ends (IFU resolution) |
| ra/dec_cov_start, ra/dec_cov_end | where the line enters and leaves fibre coverage |
| full_crossing, n_ifu_cov, n_ifu_det | extent diagnostics |
| sigma_w, fwhm_w | fitted trail width (″); defocus, seeing and fibre are not separated |
| hough_sig, snr, snr_formal, noise_scale | search significance; calibrated fit S/N (= formal / noise_scale) |
| drop_ratio | amplitude kept after removing the brightest on-track fibre in each IFU (real trails ≳ 0.9; not used as a cut) |
| A_line, A_line_err | band-mean line density, 1e-17 erg/s/cm²/Å per arcsec of trail |
| mag_per_arcsec | AB magnitude of `A_line × 1″` at 4500 Å; object magnitude = this − 2.5 log10(rate[″/s] × exptime[s]) |
| other_exp_ratio, flag_static | brightness of the same line in other exposures / this one |
| cls, n_em_lines, n_abs_lines, em_sum, abs_sum, f_emission, spec_snr | classification |

`SPECTRA`/`ERRORS`: the streak spectrum per arcsec of trail on the `WAVE`
grid (3470–5540 Å, 2 Å).

## Assumptions to confirm

* `calfib` is per 2 Å bin, as in hetdex_api; `FLUX_PER_A = 0.5` in `io.py`.
  If the new release stores per-Å, set it to 1.
* `Shot.mjd` is the exposure start; the Dithall timestamp agrees to 0.1 s.
* Fibre RA/Dec in `Data/FiberIndex` are per exposure (dither offsets
  included). If a file lacks astrometry, the code falls back to `fpx/fpy`
  rotated by the PA, and RA/Dec outputs are then approximate.
* `CalfibDQ` follows hetdex_api's `CALFIB_DQ` bits (h5tools/create_fiber_mask_hdf5.py):
  MAIN 1, FTF 2, CHI2FIB 4, BADPIX 8, BADAMP 16, LARGEGAL 32, METEOR 64,
  BADSHOT 128, THROUGHPUT 256, BADFIB 512, SATELLITE 1024, BADCAL 2048,
  PIXMASK 4096. All are masked except THROUGHPUT (a whole-shot flag; it
  covers every pixel of e.g. 20240302v019), METEOR and SATELLITE (masking
  those would hide the very streaks once they are flagged).
  `Config(amp_flag=False)` keeps amps flagged in `/AmpStats`.
* Streaks are detected on `calfib` and measured on `calfib_ffsky`
  (`Config.sky`, `Config.measure_sky`). Detecting on `calfib_ffsky` cost
  completeness (108 vs 113 of 300 injections; 6 vs 17 in 20240302v021),
  because full-frame sky leaves large-scale structure that adds noise along
  lines. Local sky subtraction, however, removes part of a faint or wide
  trail, so `A_line`, `mag_per_arcsec` and the spectrum come from
  `calfib_ffsky` with the detected line held fixed; `A_line_detect` is the
  `calfib` value (e.g. 20240301v022: 0.069 on `calfib`, 0.098 on `calfib_ffsky`).

## Export for hetdex_api masks

`--merge-only` (and a normal run's merge) also writes, next to
`streaks_catalog.fits`, the two files hetdex_api reads to mask streaks
(`hetdex_api/mask.py`, `FiberIndex.get_satellite_flag/get_meteor_flag`):

* `satellite_tracks.txt` — no header, `shotid expnum slope intercept`,
  Dec = intercept + slope × RA in degrees (hetdex_api masks ±6″);
* `meteor.txt` — header `shotid a b`, Dec = a + b × RA (masked ±12″);
* `streak_masks.txt` — the same lines with our recommended half-width
  (max(hetdex default, 1.5 × FWHM)), the `CALFIB_DQ` bit (64 METEOR, 1024
  SATELLITE), class, S/N, search band, detected end points and
  `full_crossing`.

Rows with `cls == "meteor"` go to `meteor.txt`, all others to
`satellite_tracks.txt`. The line passes through the ends of the fitted
track's fibre coverage and stays within ~1″ of the fitted great circle over
the field. Every catalog row is exported: remove false positives (e.g. by
vetting) before merging, or filter `streaks_catalog.fits` and call
`virus_streaks.export.write_hetdex_masks(cat, outdir)` yourself.

## Validation

Summary (details, figure and caveats in `validation/VALIDATION.md`):

* **False positives:** 0 in the five real, streak-free exposures. Null
  candidates reach a calibrated S/N of at most 5.3 (threshold 7).
* **Completeness** (fake streaks injected into those exposures): 50% at a
  line density A ≈ 0.02 (26.1 AB mag per arcsec) for narrow trails in
  3-dither shots, and ≈ 0.025 in 1800–2000 s single exposures. Wide (σ = 4″)
  trails need about 2–4× more.
* **Astrometry:** median error 0.011° in angle and 0.05″ across the track
  for narrow trails. Reported errors are honest (pull spread ≈ 0.8).
* **Classification:** every detected toy satellite and toy meteor was
  labelled correctly.
* **Edge, single-IFU and width cuts** (2026-12-15): no change in
  completeness for full crossings or partial streaks (300 injections); on 13
  real shots they keep every satellite and the meteor, and the five
  streak-free shots stay empty.
* **False-positive cuts** (added 2026-12-14 after inspecting the first
  full-sample run): the fibre count, the both-sides rule and the width
  limits together cost 4 of 119 recovered injections (mostly bright, wide
  σ = 4″ trails in one 3-dither exposure). On 11 real shots they remove the
  six false positives that were inspected (20240304v017, 20240302v017 ×2,
  20240302v019, 20240301v011, 20240302v013) and keep the three satellites
  (20240302v022 ×2, 20240301v022).
* **Known limits:** streak ends are measured at IFU resolution only; partial
  streaks lit across ≤2 IFUs are mostly missed; no real streak from the new
  reduction has been tested yet.

## License

MIT; see `LICENSE`.
