"""Diagnostic figure for one detected streak.

Layout (7.2 x 5.6 in, one page width):
  header : shot, exposure, start time and the key fitted numbers
  (a)    : residual S/N map of the exposure, fibres binned in 6" sky pixels,
           with the fitted track (solid: detected extent; dotted: where the
           line runs through fibre coverage) and its two ends marked
  (b)    : fitted brightness per IFU along the track, with the combined value
  (c)    : streak spectrum with its smooth continuum; the lines the
           classifier tests are marked (meteor emission / solar absorption)
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .io import WAVE
from .classify import METEOR_LINES, SOLAR_LINES, continuum

TRACK = "#1f9bd1"
METEOR_C = "#d95f02"
SOLAR_C = "#5b4fb0"
STYLE = {"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
         "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
         "savefig.dpi": 200}
# short labels for the lines drawn on the spectrum (subset, to keep it legible)
LABELS = {"Ca II K": ("K", 3933.7), "Ca II H": ("H", 3968.5), "G band": ("G", 4305.0),
          "H gamma": ("Hγ", 4340.5), "H beta": ("Hβ", 4861.3), "Mg I b": ("Mg b", 5175.0),
          "Ca I 4227": ("Ca I", 4226.7), "Fe I 3860": ("Fe I", 3859.9)}


def _binned(x, y, z, pix=6.0, ext=640):
    nb = int(2 * ext / pix)
    ix = ((x + ext) / pix).astype(int)
    iy = ((y + ext) / pix).astype(int)
    ok = (ix >= 0) & (ix < nb) & (iy >= 0) & (iy < nb) & np.isfinite(z)
    S = np.bincount(iy[ok] * nb + ix[ok], weights=np.clip(z[ok], -5, 8), minlength=nb * nb).reshape(nb, nb)
    N = np.bincount(iy[ok] * nb + ix[ok], minlength=nb * nb).reshape(nb, nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(N > 0, S / np.sqrt(N), np.nan)


def _point(ft, t):
    th = np.deg2rad(ft["theta"])
    return ft["rho"] * np.cos(th) - t * np.sin(th), ft["rho"] * np.sin(th) + t * np.cos(th)


def streak_figure(sd, rm, row, spec=None, path=None):
    ft, et = row["_fit"], row["_ext"]
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(7.2, 6.4))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15], height_ratios=[1.15, 1.0],
                              left=0.09, right=0.97, top=0.86, bottom=0.075, wspace=0.55, hspace=0.72)

        # header
        cls = row.get("cls", "")
        fig.text(0.08, 0.975, f"{row['datevobs']}  exposure {row['expnum']}  ({row['mode']}, {row['exptime']:.0f} s,"
                 f" start {row.get('timestamp', '')} UT)", fontsize=9, weight="bold", va="top")
        fig.text(0.08, 0.945,
                 f"S/N {row['snr']:.0f}   PA {row['pa']:.2f}° ± {row['pa_err']:.2f}°   FWHM {row['fwhm_w']:.1f}″   "
                 f"length {row['length_arcsec']:.0f}″   {row['mag_per_arcsec']:.2f} AB mag/″   "
                 f"IFUs {row['n_ifu_det']}/{row['n_ifu_cov']}{'  full crossing' if row['full_crossing'] else '  ends in field'}\n"
                 f"class: {cls} ({row['n_em_lines']} emission / {row['n_abs_lines']} absorption lines, "
                 f"spectrum S/N {row['spec_snr']:.0f})", fontsize=8, va="top", wrap=True)

        # (a) focal-plane map
        ax0 = fig.add_subplot(gs[0, 0])
        idx = rm["idx"]
        x, y = sd.x[idx], sd.y[idx]
        ext = float(np.ceil(np.nanmax(np.abs(np.r_[x, y])) / 50.0) * 50.0 + 20)
        im = ax0.imshow(_binned(x, y, rm["z"], ext=ext), origin="lower", extent=[-ext, ext, -ext, ext],
                        cmap="magma", vmin=-3, vmax=6, interpolation="nearest")
        for t0, t1, ls, lw in [(et["t_cov_start"], et["t_cov_end"], ":", 1.0), (et["t_start"], et["t_end"], "-", 1.4)]:
            px, py = _point(ft, np.array([t0, t1]))
            ax0.plot(px, py, ls, color=TRACK, lw=lw)
        sx, sy = _point(ft, et["t_start"])
        ex_, ey = _point(ft, et["t_end"])
        ax0.plot(sx, sy, "o", ms=5, mfc="white", mec=TRACK, mew=1.2)
        ax0.plot(ex_, ey, "s", ms=5, mfc="white", mec=TRACK, mew=1.2)
        ax0.set_xlim(ext, -ext)
        ax0.set_ylim(-ext, ext)
        ax0.set_xlabel("ΔRA cos δ (″, East left)")
        ax0.set_ylabel("ΔDec (″)")
        ax0.set_title("(a) fibre S/N in this exposure", loc="left")
        cb = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        cb.set_label("binned fibre S/N")
        cb.ax.tick_params(labelsize=7)
        ax0.text(0.0, -0.24, "track: solid = detected, dotted = fibre coverage; ○ start, □ end",
                 transform=ax0.transAxes, fontsize=6.5, va="top", color="0.25")

        # (b) brightness along the track
        ax1 = fig.add_subplot(gs[0, 1])
        seg = [q for q in ft["segments"] if q["n_on"] >= 3 and np.isfinite(q["eA"])]
        t = np.array([q["t_mid"] for q in seg])
        A = np.array([q["A"] for q in seg])
        eA = np.array([q["eA"] for q in seg]) * row.get("noise_scale", 1.0)
        ax1.axhline(0, color="0.75", lw=0.6)
        ax1.axhline(ft["A_line"], color=TRACK, lw=1.0, label=f"combined {ft['A_line']:.3f}")
        ax1.axvspan(et["t_start"], et["t_end"], color=TRACK, alpha=0.08, lw=0, label="detected extent")
        ax1.errorbar(t, A, eA, fmt="o", ms=3.5, lw=0.8, color="k", label="per IFU ±1σ")
        ax1.set_xlim(et["t_cov_start"] - 40, et["t_cov_end"] + 40)
        top = np.nanmax(A + eA) if len(A) else ft["A_line"]
        ax1.set_ylim(min(0, np.nanmin(A - eA)) * 1.1 if len(A) else 0, top * 1.12)
        ax1.set_xlabel("position along track (″, start → end)")
        ax1.set_ylabel("line density A per IFU")
        ax1.set_title("(b) brightness along the track", loc="left")
        ax1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3, frameon=False, fontsize=6.5,
                   columnspacing=0.8, handlelength=1.3)

        # (c) spectrum
        ax2 = fig.add_subplot(gs[1, :])
        ax2.set_title("(c) streak spectrum", loc="left", pad=6)
        if spec is not None and np.isfinite(spec[0]).any():
            Asp, eAsp = spec
            band = (WAVE > 3550) & (WAVE < 5450)
            ax2.plot(WAVE, Asp, lw=0.5, color="k", label="streak")
            ax2.plot(WAVE, continuum(WAVE, Asp), lw=1.0, color=TRACK, label="smooth continuum")
            lo, hi = np.nanpercentile(Asp[band], [0.5, 99.5])
            pad = 0.12 * (hi - lo)
            ax2.set_ylim(lo - pad, hi + 3.2 * pad)
            # two short tick rows at the top: meteor emission lines, then solar absorption lines
            for w0 in sorted({v[0] for v in METEOR_LINES.values()}):
                ax2.axvline(w0, ymin=0.885, ymax=0.935, color=METEOR_C, lw=1.0)
            for w0 in sorted({v[0] for v in SOLAR_LINES.values()}):
                ax2.axvline(w0, ymin=0.83, ymax=0.88, color=SOLAR_C, lw=1.0)
            for name, (lab, w0) in LABELS.items():
                ax2.text(w0, 0.945, lab, transform=ax2.get_xaxis_transform(), ha="center", va="bottom",
                         fontsize=6.5, color="0.25")
            ax2.legend(handles=[Line2D([], [], color="k", lw=0.8, label="streak"),
                                Line2D([], [], color=TRACK, lw=1.0, label="smooth continuum"),
                                Line2D([], [], color=METEOR_C, lw=1.0, label="meteor emission lines (upper ticks)"),
                                Line2D([], [], color=SOLAR_C, lw=1.0, label="solar absorption lines (lower ticks)")],
                       loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=6.5,
                       columnspacing=1.0, handlelength=1.4, borderaxespad=0.2)
        else:
            ax2.text(0.5, 0.5, "no spectrum extracted", transform=ax2.transAxes, ha="center")
        ax2.set_xlim(3500, 5500)
        ax2.set_xlabel("wavelength (Å)")
        ax2.set_ylabel("line density A(λ)")
        fig.text(0.09, 0.008, "line density A: 10$^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$ per arcsec of trail",
                 fontsize=6.5, color="0.25")
        if path:
            fig.savefig(path, dpi=200)
            plt.close(fig)
    return fig
