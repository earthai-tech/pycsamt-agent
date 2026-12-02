"""Figure: AMA static-shift correction on Baohuashan line L26.

Reproduces the processing of the field case (27 frequencies 10.16-1032 Hz,
rotation to 52.5 deg, AMA on the determinant resistivity with k = 3
triangular weights) and shows the determinant apparent resistivity before
and after correction, the per-station shift and two example soundings.

    python PAPERS/CAGEO/R2/scripts/fig_l26_static_shift.py

Writes manuscript/figures/fig_l26_static_shift.{png,pdf} and
experiments/field/baohuashan_L26/static_shift_summary.json.
"""
from __future__ import annotations

import json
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

LINE = "L26PLT"
STRIKE = 52.5
FMIN, FMAX = 10.0, 1100.0
EXAMPLES = ("26-006A", "26-017U")


def offsets_km(sites) -> np.ndarray:
    lat = np.array([s.coords[0] for s in sites])
    lon = np.array([s.coords[1] for s in sites])
    x = (lon - lon.mean()) * np.cos(np.deg2rad(lat.mean())) * 111.32
    y = (lat - lat.mean()) * 110.54
    xy = np.c_[x, y]
    _, _, vt = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
    t = (xy - xy.mean(0)) @ vt[0]
    if t[0] > t[-1]:
        t = -t
    return t - t.min()


def rho_det(sites, freq) -> np.ndarray:
    from pycsamt.emtools.ss import _rho_det_from_z

    out = np.full((len(freq), len(sites)), np.nan)
    for j, s in enumerate(sites):
        r = _rho_det_from_z(np.asarray(s.z), np.asarray(s.freq))
        for i, f in enumerate(freq):
            k = np.where(np.isclose(s.freq, f, rtol=1e-3))[0]
            if k.size:
                out[i, j] = r[k[0]]
    return np.log10(out)


def lateral_roughness(lr: np.ndarray) -> float:
    """Median |log10 rho| jump between adjacent stations, all freqs."""
    d = np.abs(np.diff(lr, axis=1))
    return float(np.nanmedian(d))


REV = "--rev" in sys.argv
SMALL = 6.5 if REV else 5.5


def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from pycsamt.api import read_edis
    from pycsamt.emtools.ss import (_order_sites, correct_ss_ama,
                                    estimate_ss_ama)
    from pycsamt.site.edit import rotate_all, select_freq_all

    ns.apply_rev() if REV else ns.apply()
    pband = (1.0 / FMAX, 1.0 / FMIN)
    raw = read_edis(str(REPO / "data" / "AMT" / "WILLY_DATA" / LINE),
                    recursive=False, verbose=0)
    raw = rotate_all(select_freq_all(raw, fmin=FMIN, fmax=FMAX), STRIKE)
    table = estimate_ss_ama(raw, pband=pband)
    cor = correct_ss_ama(raw, pband=pband)
    before = _order_sites(raw, None)
    after = _order_sites(cor, None)
    names = [s.name for s in before]
    assert names == [s.name for s in after]
    freq = np.sort(np.unique(np.concatenate(
        [np.round(s.freq, 2) for s in before])))[::-1]
    lb, la = rho_det(before, freq), rho_det(after, freq)
    off = offsets_km(before)
    tab = table.set_index("station")
    delta = np.array([tab.delta_log10_rho.get(n, np.nan) for n in names])
    n_used = np.array([tab.n_used.get(n, 0) for n in names])

    summary = {
        "line": LINE, "strike_deg": STRIKE, "n_stations": len(names),
        "n_freq": int(len(freq)),
        "not_estimated": [n for n, d in zip(names, delta)
                          if not np.isfinite(d)],
        "delta_log10": {n: (None if not np.isfinite(d) else float(d))
                        for n, d in zip(names, delta)},
        "n_used": {n: int(k) for n, k in zip(names, n_used)},
        "median_abs_delta": float(np.nanmedian(np.abs(delta))),
        "n_abs_delta_gt_0p2": int(np.nansum(np.abs(delta) > 0.2)),
        "lateral_roughness_before": lateral_roughness(lb),
        "lateral_roughness_after": lateral_roughness(la),
    }
    out_json = (R2 / "experiments" / "field" / "baohuashan_L26"
                / "static_shift_summary.json")
    if not REV:  # --rev only re-draws; never rewrites the result
        out_json.write_text(json.dumps(summary, indent=2))

    fig = plt.figure(figsize=(ns.DOUBLE, 118 * ns.MM))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 0.045, 0.45, 0.95],
                          height_ratios=[1, 1], wspace=0.16, hspace=0.45)
    ax_b = fig.add_subplot(gs[0, 0])
    ax_a = fig.add_subplot(gs[0, 1], sharey=ax_b)
    cax = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 0:3])
    ax_s1 = fig.add_subplot(gs[0, 4])
    ax_s2 = fig.add_subplot(gs[1, 4], sharex=ax_s1)

    # Pseudosections on cell edges (stations and log-frequency midpoints).
    def edges(v):
        m = 0.5 * (v[1:] + v[:-1])
        return np.r_[v[0] - (m[0] - v[0]), m, v[-1] + (v[-1] - m[-1])]

    xe = edges(off)
    fe = 10 ** edges(np.log10(freq))
    vmin, vmax = 1.0, 4.0
    for ax, lr, title in ((ax_b, lb, "Before correction"),
                          (ax_a, la, "After AMA correction")):
        pm = ax.pcolormesh(xe, fe, lr, cmap=ns.RHO_CMAP, vmin=vmin,
                           vmax=vmax, shading="flat", rasterized=True)
        ax.set_yscale("log")
        ax.set_ylim(fe.min(), fe.max())  # high frequency (shallow) on top
        ax.plot(off, np.full_like(off, fe.max()), "v", color="k",
                ms=2.5, clip_on=False, zorder=5)
        ax.set_xlabel("Distance along profile (km)")
        ax.set_title(title, loc="left", pad=7 if REV else 3)
    ax_b.set_ylabel("Frequency (Hz)")
    plt.setp(ax_a.get_yticklabels(), visible=False)
    cb = fig.colorbar(pm, cax=cax)
    cb.set_label(r"log$_{10}\,\rho_{\mathrm{det}}$ ($\Omega$ m)")
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(width=0.5, length=2)
    for ax, key in ((ax_b, "lateral_roughness_before"),
                    (ax_a, "lateral_roughness_after")):
        ax.text(0.98, 0.04, f"median $|\\Delta_x|$ = {summary[key]:.2f}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=SMALL, bbox=dict(fc="white", ec="none", pad=1,
                                        alpha=0.8))

    # Per-station shift; marker fill encodes how many frequencies were
    # usable after the skew filter (few = weakly constrained).
    c = ns.OKABE_ITO
    ax_d.axhline(0, color="k", lw=0.5)
    ax_d.axhspan(-0.2, 0.2, color="0.92", lw=0, zorder=0)
    for x, d, k in zip(off, delta, n_used):
        if not np.isfinite(d):
            ax_d.plot(x, 0, "x", color=c["grey"], ms=3.5, mew=0.8)
            continue
        col = c["vermillion"] if d > 0 else c["blue"]
        ax_d.vlines(x, 0, d, color=col, lw=0.9)
        ax_d.plot(x, d, "o", ms=3.6, mec=col,
                  mfc=col if k >= 5 else "white", mew=0.8)
    for n in EXAMPLES:
        j = names.index(n)
        ax_d.annotate(n, (off[j], delta[j]), xytext=(0, 6 if
                      delta[j] > 0 else -6), textcoords="offset points",
                      ha="center", va="bottom" if delta[j] > 0 else "top",
                      fontsize=SMALL)
    ax_d.set_xlim(xe[0], xe[-1])
    ax_d.set_xlabel("Distance along profile (km)")
    ax_d.set_ylabel(r"Shift $\delta_s$ (decades)")
    ax_d.set_title("Estimated static shift per station", loc="left")
    handles = [
        Line2D([], [], marker="o", ls="", mec="k", mfc="k", ms=3.6,
               label=r"$\geq$5 frequencies used"),
        Line2D([], [], marker="o", ls="", mec="k", mfc="white", ms=3.6,
               label="<5 frequencies used"),
        Line2D([], [], marker="x", ls="", color=c["grey"], ms=3.5,
               label="not estimated"),
    ]
    ax_d.legend(handles=handles, loc="lower left", ncol=3,
                handletextpad=0.3, columnspacing=1.0)
    lim = np.nanmax(np.abs(delta)) * 1.25
    ax_d.set_ylim(-lim, lim)

    # Example soundings: neighbours (grey), before (open), after (filled).
    for ax, n in ((ax_s1, EXAMPLES[0]), (ax_s2, EXAMPLES[1])):
        j = names.index(n)
        for q in range(max(0, j - 3), min(len(names), j + 4)):
            if q != j:
                ax.plot(freq, lb[:, q], color="0.75", lw=0.5)
        ax.plot(freq, lb[:, j], "o", mfc="white", mec=c["vermillion"],
                ms=2.8, mew=0.7, label="before")
        ax.plot(freq, la[:, j], "o", color=c["blue"], ms=2.8,
                label="after")
        ax.set_xscale("log")
        ax.set_ylabel(r"log$_{10}\,\rho_{\mathrm{det}}$ ($\Omega$ m)")
        ax.set_title(f"{n}  ($\\delta_s$ = {delta[j]:+.2f})", loc="left")
    ax_s2.set_xlabel("Frequency (Hz)")
    ax_s1.set_xlim(freq.max() * 1.15, freq.min() / 1.15)  # decreasing
    plt.setp(ax_s1.get_xticklabels(), visible=False)
    ax_s1.legend(handles=[
        Line2D([], [], color="0.75", lw=0.5, label="neighbours (k = 3)"),
        Line2D([], [], marker="o", ls="", mfc="white",
               mec=c["vermillion"], ms=2.8, label="before"),
        Line2D([], [], marker="o", ls="", color=c["blue"], ms=2.8,
               label="after")], loc="upper left")

    for ax, l in ((ax_b, "a"), (ax_a, "b"), (ax_s1, "c"), (ax_d, "d"),
                  (ax_s2, "e")):
        x = -0.055 if ax is ax_d else -0.2
        if REV and ax is ax_a:
            x = -0.06
        ns.label(ax, l, x=x, y=1.06 if REV and ax in (ax_a, ax_b) else 1.04)
    if REV:
        ns.save_rev(fig, "fig_l26_static_shift")
    else:
        ns.save(fig, R2 / "manuscript" / "figures" / "fig_l26_static_shift")
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("delta_log10", "n_used")}, indent=1))


if __name__ == "__main__":
    main()
