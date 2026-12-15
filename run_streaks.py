#!/usr/bin/env python
"""
Batch driver: detect streaks in VIRUS shot H5 files.

    python run_streaks.py /path/to/h5dir/*.h5 --outdir streaks_out --nproc 8 --plots
    python run_streaks.py --filelist shots.txt --outdir out --shard 3/20 --no-merge
    python run_streaks.py --merge-only out

Writes, per shot, <outdir>/<datevobs>_streaks.fits (INFO, SPECTRA, ERRORS,
WAVE; written even when no streak is found, so a finished shot is
recognisable) and, with --plots, one PNG per streak. At the end, all INFO
tables are merged into <outdir>/streaks_catalog.fits. Shots already done are
skipped unless --redo. Suitable for one-shot-per-task launchers on TACC.
"""
import argparse
import glob
import os
import sys
import traceback
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from virus_streaks.pipeline import Config, run_shot, to_hdulist  # noqa: E402


def _one(args):
    path, outdir, plots, redo = args
    name = os.path.basename(path).replace(".h5", "")
    out = os.path.join(outdir, f"{name}_streaks.fits")
    if os.path.exists(out) and not redo:
        return name, "skipped", 0
    try:
        cfg = Config()
        rows, spectra, sd = run_shot(path, cfg)
        to_hdulist(rows, spectra, cfg).writeto(out, overwrite=True)
        if plots and rows:
            from virus_streaks.plots import streak_figure
            from virus_streaks.prep import residual_map
            for r, sp in zip(rows, spectra):
                try:
                    rm = residual_map(sd, r["expnum"], r.get("det_band", cfg.band))
                    streak_figure(sd, rm, r, sp, os.path.join(
                        outdir, f"{name}_exp{r['expnum']}_s{r['streak_in_exp']}.png"), band=r.get("det_band", cfg.band))
                except Exception:
                    with open(os.path.join(outdir, f"{name}_PLOT_ERROR.txt"), "a") as fh:
                        fh.write(traceback.format_exc())
        return name, "ok", len(rows)
    except Exception:
        with open(os.path.join(outdir, f"{name}_ERROR.txt"), "w") as fh:
            fh.write(traceback.format_exc())
        return name, "error", 0


def merge(outdir):
    from astropy.table import Table, vstack
    tabs = []
    for fn in sorted(glob.glob(os.path.join(outdir, "*_streaks.fits"))):
        t = Table.read(fn, hdu="INFO")
        if len(t):
            tabs.append(t)
    if tabs:
        cat = vstack(tabs)
        cat.write(os.path.join(outdir, "streaks_catalog.fits"), overwrite=True)
        from virus_streaks.export import write_hetdex_masks
        write_hetdex_masks(cat, outdir)   # satellite_tracks.txt, meteor.txt, streak_masks.txt
        return len(cat)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="shot .h5 files or glob patterns")
    ap.add_argument("--outdir", default="streaks_out")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--shard", default=None,
                    help="i/n: process only every n-th file starting at i (0-based), e.g. for Slurm "
                         "array jobs: --shard $SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT")
    ap.add_argument("--filelist", default=None, help="text file with one .h5 path per line (instead of / in addition to FILES)")
    ap.add_argument("--no-merge", action="store_true", help="do not write the merged catalog (use when sharding; merge once at the end)")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    patterns = list(a.files)
    if a.filelist:
        with open(a.filelist) as fh:
            patterns += [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    files = sorted({f for p in patterns for f in (glob.glob(p) or ([p] if os.path.exists(p) else []))})
    if a.shard:
        i, n = (int(v) for v in a.shard.split("/"))
        files = files[i::n]
    print(f"{len(files)} file(s) to process", flush=True)
    jobs = [(f, a.outdir, a.plots, a.redo) for f in files]
    if a.nproc > 1:
        with Pool(a.nproc) as pool:
            results = pool.map(_one, jobs, chunksize=1)
    else:
        results = [_one(j) for j in jobs]
    for name, status, n in results:
        print(f"{name}: {status} ({n} streaks)")
    if not a.no_merge:
        print("catalog rows:", merge(a.outdir))


def merge_main():
    """python run_streaks.py --merge-only OUTDIR"""
    print("catalog rows:", merge(sys.argv[2]))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--merge-only":
        merge_main()
    else:
        main()
