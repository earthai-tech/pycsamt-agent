"""Figure: Broken Hill 3-D ModEM inversion through pyCSAMT vs the published model.

Rows: published model (AlQahtani et al. 2026), pyCSAMT inversion from a
250 ohm-m half-space prior (the prior of the published model), and from a
100 ohm-m prior. Columns: depth slices beneath the stations. Last panel:
normalised RMS per period for the three models.

    python PAPERS/CAGEO/R2/scripts/fig_brokenhill.py

Writes manuscript/figures/fig_brokenhill.{png,pdf}.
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
from brokenhill_compare import centres, nrms, stations  # noqa: E402
from field_brokenhill_forward import read_modem  # noqa: E402

PUB = REPO / "data" / "MT" / "broken-hill" / "final-models"
F = R2 / "experiments" / "field"
MODELS = [
    ("Published", PUB / "BH_31_NLCG_030.rho", PUB / "BH_31_NLCG_030.dat"),
    (r"pyCSAMT, 250 $\Omega$ m prior",
     F / "broken_hill_inv_250" / "BH_pycsamt_NLCG_100.rho",
     F / "broken_hill_inv_250" / "BH_pycsamt_NLCG_100.dat"),
    (r"pyCSAMT, 100 $\Omega$ m prior",
     F / "broken_hill_inv_final" / "BH_pycsamt_NLCG_100.rho",
     F / "broken_hill_inv_final" / "BH_pycsamt_NLCG_100.dat"),
]
DEPTHS_KM = (0.5, 2.0, 5.0, 10.0)


def main() -> None:
    import matplotlib.pyplot as plt

    from pycsamt.models.modem.model3d import ModEmModel3D

    ns.apply()
    vols = []
    for _, rho, _ in MODELS:
        m = ModEmModel3D.read(rho)
        vols.append(m.rho_loge / np.log(10.0))  # (nz, ny, nx)
    xc = centres(m.x_widths) - m.x_widths.sum() / 2  # north (m)
    yc = centres(m.y_widths) - m.y_widths.sum() / 2  # east (m)
    zc = centres(m.z_widths)
    st = stations(PUB / "BH_31.dat")
    pad = 2000.0
    inx = (xc >= st[:, 0].min() - pad) & (xc <= st[:, 0].max() + pad)
    iny = (yc >= st[:, 1].min() - pad) & (yc <= st[:, 1].max() + pad)
    ext = [yc[iny].min() / 1e3, yc[iny].max() / 1e3,
           xc[inx].min() / 1e3, xc[inx].max() / 1e3]

    fig = plt.figure(figsize=(ns.DOUBLE, 118 * ns.MM))
    gs = fig.add_gridspec(3, len(DEPTHS_KM) + 2,
                          width_ratios=[1] * len(DEPTHS_KM) + [0.06, 1.25],
                          wspace=0.08, hspace=0.06)
    for i, (lab, _, _) in enumerate(MODELS):
        for j, dk in enumerate(DEPTHS_KM):
            k = int(np.argmin(np.abs(zc - dk * 1e3)))
            ax = fig.add_subplot(gs[i, j])
            im = ax.imshow(vols[i][k][np.ix_(iny, inx)].T, origin="lower",
                           extent=ext, cmap=ns.RHO_CMAP, vmin=0.5, vmax=4,
                           aspect="equal", interpolation="nearest")
            ax.plot(st[:, 1] / 1e3, st[:, 0] / 1e3, "v", color="k", ms=1.8)
            ax.set_xticks([-5, 0, 5])
            ax.set_yticks([-5, 0, 5, 10])
            if i == 0:
                ax.set_title(f"{zc[k] / 1e3:.1f} km", fontsize=6.5)
            if j == 0:
                ax.set_ylabel(lab + "\nNorth (km)", fontsize=6)
            else:
                ax.set_yticklabels([])
            if i == len(MODELS) - 1:
                ax.set_xlabel("East (km)")
            else:
                ax.set_xticklabels([])
            if i > 0:
                d = vols[i][k][np.ix_(iny, inx)] - vols[0][k][np.ix_(iny, inx)]
                ax.text(0.03, 0.03, f"{np.median(d):+.2f}", fontsize=5,
                        transform=ax.transAxes, va="bottom",
                        bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))
            if j == 0:
                ns.label(ax, "abc"[i], x=-0.75, y=1.0)
    cax = fig.add_subplot(gs[0:2, len(DEPTHS_KM)])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"log$_{10}\,\rho$ ($\Omega$ m)")
    cb.outline.set_linewidth(0.5)

    obs = read_modem(PUB / "BH_31.dat")
    preds = [read_modem(d) for _, _, d in MODELS]
    keys = sorted(set(obs).intersection(*map(set, preds)))
    periods = sorted({k[0] for k in keys})
    ax = fig.add_subplot(gs[2, len(DEPTHS_KM) + 1])
    cols = ("k", ns.OKABE_ITO["blue"], ns.OKABE_ITO["vermillion"])
    for (lab, _, _), pr, c in zip(MODELS, preds, cols):
        tot = nrms(obs, pr, keys)
        y = [nrms(obs, pr, [k for k in keys if k[0] == p]) for p in periods]
        short = lab.split(",")[-1].replace(" prior", "").strip()
        ax.semilogx(periods, y, "-", color=c, lw=0.9,
                    label=f"{short}: {tot:.2f}")
    ax.set_xlabel("Period (s)")
    ax.set_ylabel("Normalised RMS")
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.spines["right"].set_visible(True)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper left", fontsize=5.0, handlelength=1.2,
              title="RMS (all data)", title_fontsize=5.0)
    ax.set_ylim(0.8, 8.5)
    ns.label(ax, "d", x=0.02, y=1.0)
    ns.save(fig, R2 / "manuscript" / "figures" / "fig_brokenhill")


if __name__ == "__main__":
    main()
