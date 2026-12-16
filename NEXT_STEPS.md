# Next steps (handoff, 2026-12-16)

Work continues in Erin's new Claude account. Start a new chat by pointing Claude at this repo, README.md and this file.

## Status
- Latest code: `d35685d` (crash fixes for 20240306v018 and 20240312v009). Push it if `git status` says "ahead".
- v4 run on the March 2024 sample: 34 detections in 25 shots. By eye: 20 real satellites, 1 probably real, 8 real meteors, 3 false, 2 doubtful. Verdicts are in `results/v4_vetting.csv` (not in git).

## To do
1. **Diagnostic figures at one pixel resolution.** Every diagnostic PNG should have the same pixel size. Use a fixed `figsize` and `dpi=200`, and do not use `bbox_inches="tight"` (the rcParams or caller can set it, which changes the size). Assert the saved size in a test.
2. Rerun 20240306v018 and 20240312v009 on Lonestar6 (delete their `_ERROR.txt` first), then merge again.
3. 20240315v020 is a real satellite with a NaN magnitude because the `calfib_ffsky` brightness fit failed. Fall back to `A_line_detect`, or find why the fit fails.
4. Consider raising `min_snr_loo` from 5 to 6. That would drop the false 20240301v009 and the doubtful 20240301v017. Run the injection test first (`validation/rerun_injections.py`).
5. The remaining false positives (20240311v023, 20240301v009, 20240314v016) are each dominated by one IFU. Look for a cut that removes them without losing meteors.
6. Confirm `calfib` units (assumed per 2 Å bin, `FLUX_PER_A = 0.5`).
7. Agree on the final mask export format with colleagues. For now it writes `satellite_tracks.txt`, `meteor.txt` and `streak_masks.txt`.
8. Later: estimate how much extra light satellites add to the sky background.

## Reminders
- Detect on `calfib`; measure brightness and spectra on `calfib_ffsky`.
- No colour or solar-slope cut, because it could throw out meteors.
- CalfibDQ: mask every bit except THROUGHPUT (256), METEOR (64) and SATELLITE (1024). Bad amps come from the AmpStats `flag` column (0 = bad).
- Commit as erin.hetdex@gmail.com. Erin pushes herself.
