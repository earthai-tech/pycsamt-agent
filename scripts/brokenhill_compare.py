"""Compare the pyCSAMT Broken Hill ModEM inversion with the published model.

    python brokenhill_compare.py

Inputs (same 129 x 120 x 55 grid):
  data/MT/broken-hill/final-models/BH_31.dat            observed data
  data/MT/broken-hill/final-models/BH_31_NLCG_030.{rho,dat}  published
  experiments/field/broken_hill_inv_final/BH_pycsamt_NLCG_100.{rho,dat}

Writes experiments/field/broken_hill_compare/{comparison.json,
fig_bh_depth_slices.png, fig_bh_misfit_by_period.png}.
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

from field_brokenhill_forward import read_modem  # noqa: E402
from pycsamt.models.modem.model3d import ModEmModel3D  # noqa: E402

PUB = REPO / "data" / "MT" / "broken-hill" / "final-models"
OURS = R2 / "experiments" / "field" / "broken_hill_inv_final"
OUT = R2 / "experiments" / "field" / "broken_hill_compare"
ZCOMP = ("ZXX", "ZXY", "ZYX", "ZYY")
TCOMP = ("TX", "TY")
DEPTHS_KM = (0.5, 2.0, 5.0, 10.0, 25.0)


def nrms(obs, pred, keys):
    d = np.array([obs[k][0] for k in keys])
    e = np.array([obs[k][1] for k in keys])
    m = np.array([pred[k][0] for k in keys])
    r = np.concatenate([(d.real - m.real) / e, (d.imag - m.imag) / e])
    return float(np.sqrt(np.mean(r ** 2)))


def stations(path):
    xy = {}
    for line in path.read_text().splitlines():
        t = line.split()
        if len(t) >= 11 and line.lstrip()[0] not in "#>":
            xy[t[1]] = (float(t[4]), float(t[5]))
    return np.array(list(xy.values()))


def centres(widths):
    nodes = np.concatenate([[0.0], np.cumsum(widths)])
    return 0.5 * (nodes[:-1] + nodes[1:])


def main() -> None:
    import argparse
    global OURS, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default=str(OURS))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    OURS, OUT = Path(a.ours), Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    obs = read_modem(PUB / "BH_31.dat")
    pub = read_modem(PUB / "BH_31_NLCG_030.dat")
    our = read_modem(OURS / "BH_pycsamt_NLCG_100.dat")
    keys = sorted(set(obs) & set(pub) & set(our))
    res = {"n_data": len(keys)}
    for name, comps in (("all", ZCOMP + TCOMP), ("impedance", ZCOMP),
                        ("tipper", TCOMP)):
        ks = [k for k in keys if k[2] in comps]
        res[f"nrms_{name}"] = {"published": nrms(obs, pub, ks),
                               "pycsamt": nrms(obs, our, ks), "n": len(ks)}
    periods = sorted({k[0] for k in keys})
    per = {"period_s": periods, "published": [], "pycsamt": []}
    for p in periods:
        ks = [k for k in keys if k[0] == p]
        per["published"].append(nrms(obs, pub, ks))
        per["pycsamt"].append(nrms(obs, our, ks))
    res["nrms_by_period"] = per

    mp = ModEmModel3D.read(PUB / "BH_31_NLCG_030.rho")
    mo = ModEmModel3D.read(OURS / "BH_pycsamt_NLCG_100.rho")
    assert mp.rho_loge.shape == mo.rho_loge.shape
    for a in ("x_widths", "y_widths", "z_widths"):
        assert np.allclose(getattr(mp, a), getattr(mo, a)), a
    lp = mp.rho_loge / np.log(10.0)
    lo = mo.rho_loge / np.log(10.0)
    shape = lp.shape
    # Axis order from the reader: (nz, ny, nx) per ModEmModel3D.shape,
    # but check against the widths in case the array is (nx, ny, nz).
    nx, ny, nz = len(mp.x_widths), len(mp.y_widths), len(mp.z_widths)
    if shape == (nx, ny, nz):
        lp = np.transpose(lp, (2, 1, 0))
        lo = np.transpose(lo, (2, 1, 0))
    assert lp.shape == (nz, ny, nx), (shape, nx, ny, nz)
    xc = centres(mp.x_widths) - mp.x_widths.sum() / 2  # north (m)
    yc = centres(mp.y_widths) - mp.y_widths.sum() / 2  # east (m)
    zc = centres(mp.z_widths)
    st = stations(PUB / "BH_31.dat")  # X north, Y east
    pad = 2000.0
    inx = (xc >= st[:, 0].min() - pad) & (xc <= st[:, 0].max() + pad)
    iny = (yc >= st[:, 1].min() - pad) & (yc <= st[:, 1].max() + pad)
    res["core"] = {"north_m": [float(xc[inx].min()), float(xc[inx].max())],
                   "east_m": [float(yc[iny].min()), float(yc[iny].max())],
                   "n_x": int(inx.sum()), "n_y": int(iny.sum())}
    depth_rows = []
    for zmax_km in (3.0, 30.0):
        iz = zc <= zmax_km * 1e3
        a = lp[np.ix_(iz, iny, inx)].ravel()
        b = lo[np.ix_(iz, iny, inx)].ravel()
        d = b - a
        res[f"core_0_{zmax_km:g}km"] = {
            "n_cells": int(a.size),
            "median_diff_dec": float(np.median(d)),
            "median_abs_diff_dec": float(np.median(np.abs(d))),
            "p90_abs_diff_dec": float(np.percentile(np.abs(d), 90)),
            "pearson_log10": float(np.corrcoef(a, b)[0, 1]),
            "frac_gt_1000ohmm_published": float(np.mean(a > 3)),
            "frac_gt_1000ohmm_pycsamt": float(np.mean(b > 3)),
            "frac_lt_30ohmm_published": float(np.mean(a < np.log10(30))),
            "frac_lt_30ohmm_pycsamt": float(np.mean(b < np.log10(30))),
        }
    for dk in DEPTHS_KM:
        k = int(np.argmin(np.abs(zc - dk * 1e3)))
        a = lp[k][np.ix_(iny, inx)].ravel()
        b = lo[k][np.ix_(iny, inx)].ravel()
        depth_rows.append({"depth_km": float(zc[k] / 1e3),
                           "pearson_log10": float(np.corrcoef(a, b)[0, 1]),
                           "median_abs_diff_dec": float(
                               np.median(np.abs(b - a)))})
    res["slices"] = depth_rows
    (OUT / "comparison.json").write_text(json.dumps(res, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(DEPTHS_KM), figsize=(15, 6.4),
                             sharex=True, sharey=True,
                             constrained_layout=True)
    ext = [yc[iny].min() / 1e3, yc[iny].max() / 1e3,
           xc[inx].min() / 1e3, xc[inx].max() / 1e3]
    for j, row in enumerate(depth_rows):
        k = int(np.argmin(np.abs(zc - row["depth_km"] * 1e3)))
        for i, (vol, lab) in enumerate(((lp, "Published"),
                                        (lo, "pyCSAMT"))):
            ax = axes[i, j]
            # rows = north (x), columns = east (y)
            im = ax.imshow(vol[k][np.ix_(iny, inx)].T, origin="lower",
                           extent=ext, cmap="jet_r", vmin=0, vmax=4,
                           aspect="equal")
            ax.plot(st[:, 1] / 1e3, st[:, 0] / 1e3, "kv", ms=3)
            if i == 0:
                ax.set_title(f"{row['depth_km']:.1f} km  "
                             f"(r = {row['pearson_log10']:.2f})",
                             fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{lab}\nNorth (km)")
            if i == 1:
                ax.set_xlabel("East (km)")
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label(r"log$_{10}$ resistivity ($\Omega$ m)")
    fig.savefig(OUT / "fig_bh_depth_slices.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.6), constrained_layout=True)
    ax.semilogx(periods, per["published"], "o-", label="Published model")
    ax.semilogx(periods, per["pycsamt"], "s-", label="pyCSAMT inversion")
    ax.set_xlabel("Period (s)")
    ax.set_ylabel("Normalised RMS")
    ax.legend(frameon=False)
    fig.savefig(OUT / "fig_bh_misfit_by_period.png", dpi=200)
    plt.close(fig)
    print(json.dumps({k: v for k, v in res.items()
                      if k != "nrms_by_period"}, indent=1))


if __name__ == "__main__":
    main()
