"""Figure: Occam2D inversion of Baohuashan line L26 (agent run).

Panels: resistivity model; normalised RMS per station split by mode;
observed and predicted pseudo-sections of TE/TM apparent resistivity and
phase. Distances run south (26-001A) to north (26-025U), as in the
static-shift figure.

    python PAPERS/CAGEO/R2/scripts/fig_l26_inversion.py

Writes manuscript/figures/fig_l26_inversion.{png,pdf}; with ``--rev``
the R2-revision style and fig_l26_inversion_R2rev.{pdf,png} instead.
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R2 = HERE.parent
REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import nature_style as ns  # noqa: E402

RUN = (R2 / "experiments" / "field" / "baohuashan_L26" / "sensitivity"
       / "S3_deep_mesh" / "occam")
DEPTH_MAX = 3000.0
REV = "--rev" in sys.argv
SMALL = 6.5 if REV else 5.5
CODES = {("TE", "rho"): 1, ("TE", "phase"): 2, ("TM", "rho"): 5,
         ("TM", "phase"): 6}


def edges(v: np.ndarray) -> np.ndarray:
    m = 0.5 * (v[1:] + v[:-1])
    return np.r_[v[0] - (m[0] - v[0]), m, v[-1] + (v[-1] - m[-1])]


def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    from pycsamt.models.occam2d import InversionResult
    from pycsamt.models.occam2d.plot import PlotModel

    ns.apply_rev() if REV else ns.apply()
    res = InversionResult(RUN)
    data = res.data
    rsp = res.response
    off = np.asarray(data.offsets, float)
    omax = off.max()
    dist = (omax - off) / 1e3  # km, south -> north
    names = list(data.sites)
    freq = np.asarray(data.frequencies, float)
    nf, ns_ = len(freq), len(names)

    # Model in the survey frame, mirrored to south -> north.
    xs, _ = PlotModel(res)._survey_frame()
    xe = (omax - xs) / 1e3
    zn = np.asarray(res.mesh.z_nodes, float)
    kz = int(np.searchsorted(zn, DEPTH_MAX)) + 1
    rho = res.rho_2d[: kz - 1, :]

    # Observed / predicted grids per data type.
    st = rsp.site_indices.astype(int) - 1
    fi = rsp.freq_indices.astype(int) - 1
    tc = np.asarray(rsp.data)[:, 2].astype(int)
    grids = {}
    for key, code in CODES.items():
        m = tc == code
        for what, arr in (("obs", rsp.observed), ("pred", rsp.modeled)):
            g = np.full((nf, ns_), np.nan)
            g[fi[m], st[m]] = np.asarray(arr)[m]
            grids[key + (what,)] = g
    # Per-station normalised RMS by mode.
    r = np.asarray(rsp.residuals, float)
    rms_mode = {}
    for mode, cs in (("TE", (1, 2)), ("TM", (5, 6))):
        v = np.full(ns_, np.nan)
        for j in range(ns_):
            sel = (st == j) & np.isin(tc, cs)
            if sel.any():
                v[j] = np.sqrt(np.mean(r[sel] ** 2))
        rms_mode[mode] = v

    fig = plt.figure(figsize=(ns.DOUBLE, 196 * ns.MM))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.25, 0.5, 1.75],
                             hspace=0.32)
    top = outer[0].subgridspec(1, 2, width_ratios=[1, 0.018],
                               wspace=0.02)
    mid = outer[1].subgridspec(1, 2, width_ratios=[1, 0.018],
                               wspace=0.02)
    bot = outer[2].subgridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.0],
                               hspace=0.12, wspace=0.12)

    xlim = (dist.min() - 0.08, dist.max() + 0.08)
    ax_m = fig.add_subplot(top[0, 0])
    cax = fig.add_subplot(top[0, 1])
    pm = ax_m.pcolormesh(xe, zn[:kz] / 1e3, rho, cmap=ns.RHO_CMAP,
                         vmin=1, vmax=5, shading="flat", rasterized=True)
    ax_m.set_xlim(*xlim)
    ax_m.set_ylim(DEPTH_MAX / 1e3, 0)
    ax_m.plot(dist, np.zeros_like(dist), "v", color="k", ms=3,
              clip_on=False, zorder=5)
    ax_m.set_ylabel("Depth (km)")
    ax_m.set_title(
        f"Resistivity model (Occam2D TE+TM, {res.best_iter.iteration} "
        f"iterations, RMS {res.final_rms:.2f})", loc="left", pad=8)
    s_name = names[int(np.argmin(dist))]
    n_name = names[int(np.argmax(dist))]
    for x, t, ha in ((0.0, f"S  {s_name}", "left"),
                     (1.0, f"{n_name}  N", "right")):
        ax_m.text(x, -0.02, t, transform=ax_m.transAxes, ha=ha,
                  va="top", fontsize=7 if REV else 6,
                  fontweight="bold")
    plt.setp(ax_m.get_xticklabels(), visible=False)
    ax_m.tick_params(axis="x", length=0)
    cb = fig.colorbar(pm, cax=cax)
    cb.set_label(r"log$_{10}\,\rho$ ($\Omega$ m)")
    cb.outline.set_linewidth(0.5)

    c = ns.OKABE_ITO
    ax_r = fig.add_subplot(mid[0, 0], sharex=ax_m)
    w = 0.035
    ax_r.bar(dist - w / 2, rms_mode["TE"], width=w, color=c["vermillion"],
             label="TE")
    ax_r.bar(dist + w / 2, rms_mode["TM"], width=w, color=c["blue"],
             label="TM")
    ax_r.axhline(1, color="k", lw=0.5, ls=":")
    ax_r.set_ylabel("RMS")
    ax_r.set_xlabel("Distance along profile (km)")
    ax_r.legend(loc="upper left", ncol=2)
    ax_r.set_title("Normalised RMS per station", loc="left")

    specs = [(("TE", "rho"), r"TE log$_{10}\,\rho_a$", (1, 4)),
             (("TE", "phase"), r"TE $\phi$ (°)", (0, 90)),
             (("TM", "rho"), r"TM log$_{10}\,\rho_a$", (1, 4)),
             (("TM", "phase"), r"TM $\phi$ (°)", (0, 90))]
    fe = 10 ** edges(np.log10(freq))
    de = edges(dist)
    order = np.argsort(dist)
    de = edges(dist[order])
    axes_b = []
    for col, (key, lab, (lo, hi)) in enumerate(specs):
        cmap = ns.RHO_CMAP if key[1] == "rho" else "viridis"
        for row, what in enumerate(("obs", "pred")):
            ax = fig.add_subplot(bot[row, col])
            axes_b.append(ax)
            g = grids[key + (what,)][:, order]
            im = ax.pcolormesh(de, fe, np.ma.masked_invalid(g), cmap=cmap,
                               norm=Normalize(lo, hi), shading="flat",
                               rasterized=True)
            ax.set_facecolor("0.88")  # masked / excluded data
            ax.set_yscale("log")
            ax.set_ylim(fe.min(), fe.max())
            if col == 0:
                ax.set_ylabel(("Observed" if row == 0 else "Predicted")
                              + "\nFrequency (Hz)")
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
            if row == 0:
                ax.set_title(lab, loc="left")
                plt.setp(ax.get_xticklabels(), visible=False)
            else:
                ax.set_xlabel("Distance (km)")
                cbx = ax.inset_axes([0.0, -0.40, 1.0, 0.05])
                cbb = fig.colorbar(im, cax=cbx, orientation="horizontal")
                cbb.set_label(r"log$_{10}\,\rho_a$ ($\Omega$ m)"
                              if key[1] == "rho" else r"$\phi$ (°)",
                              fontsize=7 if REV else 6, labelpad=1)
                cbb.outline.set_linewidth(0.5)
                cbb.ax.tick_params(labelsize=SMALL, width=0.5, length=2)

    ns.label(ax_m, "a", x=-0.07, y=1.06)
    ns.label(ax_r, "b", x=-0.07, y=1.04)
    for ax, l in zip(axes_b[::2], "cdef"):
        ns.label(ax, l, x=-0.28 if l == "c" else -0.08, y=1.04)
    if REV:
        ns.save_rev(fig, "fig_l26_inversion")
    else:
        ns.save(fig, R2 / "manuscript" / "figures" / "fig_l26_inversion")


if __name__ == "__main__":
    main()
