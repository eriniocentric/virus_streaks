"""Diagnostic figure for one detected streak.

Layout (7.2 in wide, one page width):
  header : shot, exposure, start time and the key fitted numbers
  (a)    : residual S/N map of the exposure at 2" resolution (fibre S/N
           combined with a 1.2" Gaussian kernel, blank away from fibres),
           with the fitted track drawn as an outline +/- 18" either side
           (solid: detected extent; dotted: where the line runs through fibre
           coverage) and its two ends marked
  (b)    : fitted brightness per IFU along the track, with the combined value
  (c)    : one stamp per IFU the track crosses: each fibre's spectrally
           residual the detector searched (dither difference for shots with
           >= 2 exposures, flux minus the amp median for single exposures;
           averaged over 4" along the track), with the track outlined at
           +/- max(6", FWHM)
  (d)    : streak spectrum with its smooth continuum; the lines the
           classifier tests are marked (meteor emission / solar absorption)
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.collections import PatchCollection
from matplotlib.colors import FuncNorm
from scipy.spatial import cKDTree
from scipy import sparse

from .io import WAVE
from .classify import METEOR_LINES, SOLAR_LINES, continuum

TRACK = "#1f9bd1"
METEOR_C = "#d95f02"
SOLAR_C = "#5b4fb0"
STAMP_CMAP = "viridis"
STAMP_BG = (*plt.get_cmap(STAMP_CMAP)(0.0)[:3], 0.25)  # darkest colour of the stamp map at 25% opacity, behind the fibres
STAMP_FIBRE_R = 1.15  # arcsec, drawn fibre radius in the IFU windows (true fibre: 0.75; enlarged for legibility)
OUTLINE_A = 18.0     # arcsec, half-gap of the track outline in panel (a)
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


def _smooth_map(x, y, z, ext, pix=2.0, sig=1.2, rmax=2.6):
    """Focal-plane S/N map at `pix`" resolution: each pixel is the Gaussian-
    weighted (sigma `sig`") combination of fibre S/N within `rmax`", scaled
    to stay an S/N (sum w z / sqrt(sum w^2)); pixels with no fibre nearby are
    left blank, so each IFU keeps its own outline."""
    ok = np.isfinite(z)
    x, y, z = x[ok], y[ok], np.clip(z[ok], -5, 8)
    nb = int(np.ceil(2 * ext / pix))
    c = -ext + pix * (np.arange(nb) + 0.5)
    gx, gy = np.meshgrid(c, c)
    near = cKDTree(np.c_[x, y]).query(np.c_[gx.ravel(), gy.ravel()], distance_upper_bound=rmax)[0] < rmax
    pts = np.c_[gx.ravel()[near], gy.ravel()[near]]
    D = cKDTree(pts).sparse_distance_matrix(cKDTree(np.c_[x, y]), rmax, output_type="coo_matrix")
    w = np.exp(-0.5 * (D.data / sig) ** 2)
    W = sparse.coo_matrix((w, (D.row, D.col)), shape=D.shape).tocsr()
    W2 = sparse.coo_matrix((w * w, (D.row, D.col)), shape=D.shape).tocsr()
    img = np.full(nb * nb, np.nan)
    img[near] = (W @ z) / np.sqrt(np.maximum(W2 @ np.ones(len(z)), 1e-12))
    return img.reshape(nb, nb)


def _point(ft, t):
    th = np.deg2rad(ft["theta"])
    return ft["rho"] * np.cos(th) - t * np.sin(th), ft["rho"] * np.sin(th) + t * np.cos(th)


def _stamps(fig, top, bottom, sd, rm, ft, band, half=None, box=30.0, nmax=12, ncol=6, smooth_along=4.0):
    if half is None:
        half = max(6.0, 2.3548 * ft["sigma"])   # outline at +/- max(6", FWHM)
    """(c) per-IFU stamps of the spectrally collapsed fibre flux with the track."""
    idx = rm["idx"]
    x, y, ifu = sd.x[idx], sd.y[idx], sd.ifu[idx]
    f = np.asarray(rm["r"], float)   # the residual the detector searched (dither difference, or flux minus amp median)
    if smooth_along:
        # average each fibre with its neighbours along the track direction
        # (Gaussian, sigma smooth_along" along, 0.75" across): the trail adds up,
        # the noise does not, and the trail's width is preserved
        th0 = np.deg2rad(ft["theta"])
        u_al = -x * np.sin(th0) + y * np.cos(th0)
        u_ac = x * np.cos(th0) + y * np.sin(th0)
        from scipy.spatial import cKDTree
        tree = cKDTree(np.c_[u_al / smooth_along, u_ac / 0.75])
        fs = np.empty_like(f)
        for i, nb in enumerate(tree.query_ball_point(np.c_[u_al / smooth_along, u_ac / 0.75], 3.0)):
            nb = np.asarray(nb)
            w = np.exp(-0.5 * (((u_al[nb] - u_al[i]) / smooth_along) ** 2 + ((u_ac[nb] - u_ac[i]) / 0.75) ** 2))
            ok = np.isfinite(f[nb])
            fs[i] = np.sum(w[ok] * f[nb][ok]) / np.sum(w[ok]) if ok.any() else np.nan
        f = fs
    seg = [q for q in ft["segments"] if q["n_on"] >= 3][:nmax]
    fin = np.isfinite(f)                        # masked fibres (bad amplifier) are left out
    x, y, ifu, f = x[fin], y[fin], ifu[fin], f[fin]
    if not seg:
        return None
    use = np.isin(ifu, [q["ifu"] for q in seg]) & np.isfinite(f)
    # high-contrast colour scale set by the fitted streak: the trail's expected
    # peak flux in a 1.5" fibre saturates, sky noise sits near the bottom
    base = np.nanmedian(f[use])
    mad = 1.4826 * np.nanmedian(np.abs(f[use] - base))
    peak = ft["A_line"] * np.pi * 0.75 ** 2 / (np.sqrt(2 * np.pi) * max(ft["sigma"], 0.75))
    # asinh stretch: linear within ~1 noise sigma of the sky, compressed above,
    # so the faint trail lifts out of the noise while bright sources do not dominate
    soft = max(0.4 * mad, 1e-6)
    fwd = lambda v: np.arcsinh((np.asarray(v, float) - base) / soft)
    inv = lambda u: base + soft * np.sinh(u)
    norm = FuncNorm((fwd, inv), vmin=base - 0.5 * mad, vmax=base + max(0.6 * peak, 2.0 * mad))
    nrow = int(np.ceil(len(seg) / ncol))
    inner = fig.add_gridspec(nrow, ncol, left=0.09, right=0.90, top=top, bottom=bottom, wspace=0.12, hspace=0.45)
    first_row = []
    th = np.deg2rad(ft["theta"])
    nx, ny = np.cos(th), np.sin(th)            # unit normal to the track
    pc = None
    for k, q in enumerate(seg):
        ax = fig.add_subplot(inner[k // ncol, k % ncol])
        if k < ncol:
            first_row.append(ax)
        m = ifu == q["ifu"]
        cx, cy = np.median(x[m]), np.median(y[m])
        pc = PatchCollection([Circle((a, b), STAMP_FIBRE_R) for a, b in zip(x[m], y[m])], cmap=STAMP_CMAP, norm=norm,
                             linewidths=0)
        pc.set_array(f[m])
        ax.add_collection(pc)
        ax.set_facecolor(STAMP_BG)
        tc = -cx * np.sin(th) + cy * np.cos(th)   # along-track coordinate of the stamp centre
        tt = np.array([tc - 3 * box, tc + 3 * box])
        for off, ls, lw in [(-half, "-", 0.9), (half, "-", 0.9)]:   # outline only, so the trail itself stays visible
            px, py = _point(ft, tt)
            ax.plot(px + off * nx, py + off * ny, ls, color="#ff3b30", lw=lw)
        ax.set_xlim(cx + box, cx - box)
        ax.set_ylim(cy - box, cy + box)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.5)
        snr = q["A"] / q["eA"] if np.isfinite(q["eA"]) and q["eA"] > 0 else np.nan
        ax.set_title(f"IFU {q['ifu']}\nA {q['A']:.2g}, S/N {snr:.0f}", fontsize=5.5, pad=2, linespacing=1.35)
    cax = first_row[-1].inset_axes([1.08, 0.0, 0.07, 1.0])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=STAMP_CMAP), cax=cax)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("residual flux (10$^{-17}$ cgs Å$^{-1}$)", fontsize=6)
    return nrow


def streak_figure(sd, rm, row, spec=None, path=None, band=None):
    ft, et = row["_fit"], row["_ext"]
    with plt.rc_context(STYLE):
        band = band or next(iter(sd.flux))
        nseg = len([q for q in ft["segments"] if q["n_on"] >= 3][:12])
        nrow = max(1, int(np.ceil(nseg / 6)))
        # vertical layout in inches, top to bottom
        h_head, h_ab, h_ab_lab, h_c_title, h_stamp, h_stamp_gap, h_d_gap, h_d, h_d_lab = \
            0.95, 2.55, 0.80, 0.36, 1.05, 0.40, 0.70, 2.1, 0.55
        h_c = nrow * h_stamp + (nrow - 1) * h_stamp_gap
        H = h_head + h_ab + h_ab_lab + h_c_title + h_c + h_d_gap + h_d + h_d_lab
        fig = plt.figure(figsize=(7.2, H))
        y = h_head
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], left=0.09, right=0.97,
                              top=1 - y / H, bottom=1 - (y + h_ab) / H, wspace=0.55)
        y += h_ab + h_ab_lab
        y_c_title = y
        y += h_c_title
        c_top, c_bot = 1 - y / H, 1 - (y + h_c) / H
        y += h_c + h_d_gap
        gs_d = fig.add_gridspec(1, 1, left=0.09, right=0.97, top=1 - y / H, bottom=h_d_lab / H)

        # header
        cls = row.get("cls", "")
        fig.text(0.08, 1 - 0.13 / H, f"{row['datevobs']}  exposure {row['expnum']}  ({row['mode']}, {row['exptime']:.0f} s,"
                 f" start {row.get('timestamp', '')} UT)", fontsize=9, weight="bold", va="top")
        fig.text(0.08, 1 - 0.33 / H,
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
        im = ax0.imshow(_smooth_map(x, y, rm["z"], ext), origin="lower", extent=[-ext, ext, -ext, ext],
                        cmap="magma", vmin=-3, vmax=6, interpolation="antialiased")
        th = np.deg2rad(ft["theta"])
        for t0, t1, ls, lw in [(et["t_cov_start"], et["t_cov_end"], ":", 0.8), (et["t_start"], et["t_end"], "-", 0.9)]:
            px, py = _point(ft, np.array([t0, t1]))
            for off in (-OUTLINE_A, OUTLINE_A):   # outline beside the trail, so the trail itself stays visible
                ax0.plot(px + off * np.cos(th), py + off * np.sin(th), ls, color=TRACK, lw=lw)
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
        cb.set_label("smoothed fibre S/N")
        cb.ax.tick_params(labelsize=7)
        ax0.text(0.0, -0.24, "track outline ±18″: solid = detected, dotted = fibre coverage; ○ start, □ end",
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

        # (c) per-IFU stamps
        what = ("dither difference" if rm["mode"] == "difference" else "flux − amp median")
        half = max(6.0, 2.3548 * ft["sigma"])
        fig.text(0.09, 1 - y_c_title / H, f"(c) {what} in each IFU on the track, smoothed 4″ along it; "
                 f"lines = ±{half:.0f}″ from the track", fontsize=8, va="top")
        _stamps(fig, c_top, c_bot, sd, rm, ft, band)

        # (d) spectrum
        ax2 = fig.add_subplot(gs_d[0, 0])
        ax2.set_title("(d) streak spectrum", loc="left", pad=6)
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
        fig.text(0.09, 0.05 / H, "line density A: 10$^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$ per arcsec of trail",
                 fontsize=6.5, color="0.25")
        if path:
            fig.savefig(path, dpi=200)
            plt.close(fig)
    return fig
