# Validation of virus_streaks (v0.1, 2026-12-14)

All tests use the three sample shots of the new reduction, which contain no
known streaks: 20240302v008 and 20240302v021 (single parallel exposures,
1808 s and 2008 s) and 20240304v020 (3 dithers of ~547 s).

## 1. False positives (null test)

The full pipeline was run on all five real exposures (two single exposures,
plus three dithers searched by dither difference). Result: **0 detections**,
both with the search requiring ≥5 IFUs per line and with the final setting
(≥4).

Calibrated-S/N distribution of null candidates (80 candidate lines, Hough
significance ≥ 3.5, each fitted): noise scale median 1.6 (max 4.5). Highest
calibrated S/N 5.3, and only 4.4 among lines with ≥3 detected IFUs. The
acceptance threshold is 7.

Caveat: five exposures is a small null sample. Run the detector on a few
hundred release shots and inspect everything with S/N 7–10 before trusting
the false-positive rate at scale.

## 2. Injection–recovery (`injection_recovery.py`, `injection_trials.csv`)

Fake straight streaks were added to the real exposures, and the detector was
run exactly as in production. 240 full-length trials (random angle; offset
|ρ| < 350″; 3 per brightness level per exposure and width) plus 42 partial
trials. Recovered = a detection within 1° and 10″ of the injected line.

![completeness](completeness_injection.png)

`A` is the band-mean (3550–5450 Å) line density, in 1e-17 erg/s/cm²/Å per
arcsec of trail. The top axis gives AB magnitude per arcsec at 4500 Å.
Object magnitude is `mag_per_arcsec − 2.5 log10(rate[″/s] × exptime[s])`.

| trail | mode | 50% completeness | ≥ 90% |
|---|---|---|---|
| σ = 1″ (satellite) | dither difference (547 s) | A ≈ 0.02 (26.1 mag/″) | A ≥ 0.03 (25.6) |
| σ = 1″ | single exposure (1800–2000 s) | A ≈ 0.025 (25.8) | not reached at 0.1 (83%) |
| σ = 4″ (defocused meteor) | dither difference | A ≈ 0.05 (25.1) | A ≥ 0.15 |
| σ = 4″ | single exposure | A ≈ 0.09 (24.4) | not reached at 0.3 (83%) |

Rough object magnitudes at 50% completeness (broad band ≈ g). These are
illustrative: the apparent rate varies with altitude and elevation.
* LEO (~0.8°/s): ≈ 10.6 mag in a 547 s dither, ≈ 9 mag in an 1800 s parallel
  exposure
* GEO (~15″/s relative to sidereal): ≈ 16.3 mag (547 s), ≈ 14.7 mag (1800 s)

Bright streaks that are missed mostly cross only 3–4 IFUs (short chords near
the field edge or through the central hole). Lines crossing ≥5 IFUs are
recovered 94–100% of the time. The search now scores lines over ≥4 IFUs
(`Config.search_min_ifu`; the grid above used 5). A rerun of the bright cases
recovered 3 short chords it had missed and lost 1 (a 3-IFU chord), with no
new false detections. The remaining bright misses are wide trails in the crowded v008
field.

**Astrometry** (detected, full-length trails):

| | narrow (n = 51) | wide (n = 46) |
|---|---|---|
| median abs error in θ | 0.011° (90th pct 0.041°) | 0.039° (0.132°) |
| median abs cross-track offset error | 0.05″ (0.28″) | 0.16″ (0.55″) |
| pull spread (error / reported error, MAD) | 0.86 (θ), 0.79 (ρ) | 0.76, 0.84 |
| recovered A / injected A (median) | 0.98 | 0.90 |
| fitted σ (median; injected 1″ / 4″) | 1.00″ | 3.81″ |

The reported uncertainties are honest to slightly conservative.

**Extent.** 80% of detected full-length streaks are flagged `full_crossing`.
The rest are faint ones whose outermost IFU falls below 2.5σ. Partial streaks
(ending mid-field): 14 of 42 detected, mostly those whose lit part crosses ≥3
IFUs. The measured end is good only to about the IFU scale (typically within
−130″ to +50″ of the true end). End points at better than IFU resolution are
not yet implemented.

## 3. Classification

Toy spectra (`inject.py`: a 5778 K blackbody with Fraunhofer dips; emission
lines on a weak continuum) were added to the fibre spectra of the real
exposures, and the full pipeline was run. **Every detected injection was
classified correctly** (6 satellites, 5 meteors over two runs). Faint
satellites with spectrum S/N ≈ 50 come out `satellite?`: continuum, with no
line significant either way. These are toy models. Real meteor and satellite
spectra from the release are the real test.

## Not yet tested

* Real streaks from the new reduction (none in the sample shots).
* Several streaks in one exposure, crossing streaks, and streaks through very
  bright stars.
* The `flag_static` single-dither check, and very wide (σ > 10″) or very
  bright meteors where the pipeline's local sky subtraction may have eaten
  flux. Try `Config(sky="calfib_ffsky")`.
