"""Figure (R2 revision): Broken Hill 3-D ModEM inversion vs published.

Same content as ``fig_brokenhill.py`` re-laid out: a 3 x 4 grid of depth
slices (published, pyCSAMT 250 ohm-m prior, pyCSAMT 100 ohm-m prior)
with one shared colorbar on the right, and the normalised RMS per
period as a full-width strip (panel d) below. The median log10
difference to the published slice sits in the lower-left corner of
every pyCSAMT slice, in a white box.

    python PAPERS/CAGEO/R2/scripts/fig_brokenhill_R2rev.py

Writes manuscript/figures/fig_brokenhill_R2rev.{pdf,png}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nature_style as ns  # noqa: E402
from fig_brokenhill import DEPTHS_KM, MODELS, PUB  # noqa: E402
from brokenhill_compare import centres, nrms, stations  # noqa: E402
from field_brokenhill_forward import read_modem  # noqa: E402

ROW_LABELS = ("Published", "pyCSAMT\n250 Ω m prior",
              "pyCSAMT\n100 Ω m prior")
LINE_COLORS = ("k", ns.OKABE_ITO["blue"], ns.OKABE_ITO["vermillion"])


def main() -> None:
    import matplotlib.pyplot as plt

    from pycsamt.models.modem.model3d import ModEmModel3D

    ns.apply_rev()
    vols = []
    for _, rho, _ in MODELS:
        m = ModEmModel3D.read(rho)
        vols.append(m.rho_loge / np.log(10.0))
    xc = centres(m.x_widths) - m.x_widths.sum() / 2
    yc = centres(m.y_widths) - m.y_widths.sum() / 2
    zc = centres(m.z_widths)
    st = stations(PUB / "BH_31.dat")
    pad = 2000.0
    inx = (xc >= st[:, 0].min() - pad) & (xc <= st[:, 0].max() + pad)
    iny = (yc >= st[:, 1].min() - pad) & (yc <= st[:, 1].max() + pad)
    ext = [yc[iny].min() / 1e3, yc[iny].max() / 1e3,
           xc[inx].min() / 1e3, xc[inx].max() / 1e3]

    fig = plt.figure(figsize=(ns.DOUBLE, 178 * ns.MM))
    outer = fig.add_gridspec(2, 1, height_ratios=[3.0, 0.75],
                             hspace=0.16, left=0.11, right=0.9,
                             top=0.96, bottom=0.06)
    gs = outer[0].subgridspec(3, len(DEPTHS_KM), wspace=0.06,
                              hspace=0.08)
    axes = np.empty((3, len(DEPTHS_KM)), dtype=object)
    for i in range(3):
        for j, dk in enumerate(DEPTHS_KM):
            k = int(np.argmin(np.abs(zc - dk * 1e3)))
            ax = fig.add_subplot(gs[i, j])
            axes[i, j] = ax
            sl = vols[i][k][np.ix_(iny, inx)]
            im = ax.imshow(sl.T, origin="lower", extent=ext,
                           cmap=ns.RHO_CMAP, vmin=0.5, vmax=4,
                           aspect="equal", interpolation="nearest")
            ax.plot(st[:, 1] / 1e3, st[:, 0] / 1e3, "v", mfc="k",
                    mec="white", mew=0.3, ms=2.6, ls="none")
            ax.set_xticks([-5, 0, 5])
            ax.set_yticks([-5, 0, 5, 10])
            if i == 0:
                ax.set_title(f"{zc[k] / 1e3:.1f} km depth")
            if j == 0:
                ax.set_ylabel("North (km)")
                ax.text(-0.42, 0.5, ROW_LABELS[i], rotation=90,
                        transform=ax.transAxes, ha="center",
                        va="center", fontweight="bold")
                ns.label(ax, "abc"[i], x=-0.5, y=1.0)
            else:
                ax.set_yticklabels([])
            if i == 2:
                ax.set_xlabel("East (km)")
            else:
                ax.set_xticklabels([])
            if i > 0:
                d = np.median(sl - vols[0][k][np.ix_(iny, inx)])
                ax.text(0.04, 0.04, f"Δ {d:+.2f}", fontsize=6.5,
                        transform=ax.transAxes, va="bottom", ha="left",
                        bbox=dict(fc="white", ec="0.6", lw=0.4,
                                  boxstyle="round,pad=0.25"))
    p0 = axes[0, -1].get_position()
    p2 = axes[2, -1].get_position()
    cax = fig.add_axes([p0.x1 + 0.015, p2.y0, 0.012, p0.y1 - p2.y0])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"log$_{10}$ resistivity ($\Omega$ m)")
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(width=0.5)

    obs = read_modem(PUB / "BH_31.dat")
    preds = [read_modem(d) for _, _, d in MODELS]
    keys = sorted(set(obs).intersection(*map(set, preds)))
    periods = sorted({k[0] for k in keys})
    ax = fig.add_subplot(outer[1])
    for lab, pr, c in zip(ROW_LABELS, preds, LINE_COLORS):
        tot = nrms(obs, pr, keys)
        y = [nrms(obs, pr, [k for k in keys if k[0] == p])
             for p in periods]
        ax.semilogx(periods, y, "-", color=c, lw=0.75,
                    label=f"{lab.replace(chr(10), ', ')} "
                          f"(all data {tot:.2f})")
    ax.axhline(1.0, color="0.6", lw=0.5, ls=":")
    ax.set_xlabel("Period (s)")
    ax.set_ylabel("Normalised RMS")
    ax.set_ylim(0, 7)
    ax.legend(loc="upper left", ncol=1, handlelength=1.6,
              borderaxespad=0.2)
    ns.label(ax, "d", x=-0.085, y=1.0)
    for p in ns.save_rev(fig, "fig_brokenhill"):
        print(p)


if __name__ == "__main__":
    main()
