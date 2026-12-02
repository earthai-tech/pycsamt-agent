"""Field-case figures for L26 (Baohuashan AMT) and KAP03 (SAMTEX long-period MT).

Uses pyCSAMT's own Occam2D result loader and plot classes on the final runs:

* L26  : experiments/field/baohuashan_L26/sensitivity/S3_deep_mesh/occam
         (== agent_deep_mesh exactly; RMS 4.684, 25 iterations)
* KAP03: experiments/field/kap03/pycsamt_deep_cont (iterations 16-30 of
         pycsamt_deep; RMS 4.532)

Writes PNGs to figures/field/ plus a misfit-history panel that also shows the
shallow-mesh runs, i.e. the mesh-depth defect.

    python PAPERS/CAGEO/R2/scripts/fig_field_occam.py
"""
from __future__ import annotations

import re
import sys
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R2 = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
FIELD = R2 / "experiments" / "field"
OUT = R2 / "figures" / "field"

RUNS = {
    "L26": {"dir": FIELD / "baohuashan_L26/sensitivity/S3_deep_mesh/occam",
            "rho": (1.0, 1e4), "depth": 3000.0},
    "KAP03": {"dir": FIELD / "kap03/pycsamt_deep_cont",
              "rho": (0.1, 1e4), "depth": 200_000.0},
}
HISTORY = {
    "L26, 4.0 km mesh (first report)": [FIELD / "baohuashan_L26/manual/occam"],
    "L26, 13.6 km mesh": [FIELD / "baohuashan_L26/sensitivity/S3_deep_mesh/occam"],
    "KAP03, 13.6 km mesh": [FIELD / "kap03/pycsamt_manual/occam"],
    "KAP03, 400 km mesh": [FIELD / "kap03/pycsamt_deep/occam", FIELD / "kap03/pycsamt_deep_cont"],
}


def misfit_history(dirs: list[Path]) -> tuple[list[int], list[float]]:
    pts = {}
    for d in dirs:
        for f in d.glob("ITER*.iter"):
            it = int(re.findall(r"\d+", f.stem)[-1])
            m = re.search(r"Misfit Value:\s*([0-9.Ee+-]+)", f.read_text())
            if it > 0 and m:
                pts[it] = float(m.group(1))
    its = sorted(pts)
    return its, [pts[i] for i in its]


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def main() -> None:
    from pycsamt.models.occam2d import InversionResult
    from pycsamt.models.occam2d.plot import PlotModel, PlotPseudo, PlotSiteMisfit

    for name, spec in RUNS.items():
        res = InversionResult(spec["dir"])
        lo, hi = spec["rho"]
        save(PlotModel(res, rho_min=lo, rho_max=hi, depth_max=spec["depth"]).plot(),
             f"{name}_model.png")
        save(PlotSiteMisfit(res).plot(), f"{name}_site_misfit.png")
        for mode in ("TE", "TM"):
            for dt in ("rho", "phase"):
                save(PlotPseudo(res, mode=mode, data_type=dt).plot(),
                     f"{name}_pseudo_{mode}_{dt}.png")

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for label, dirs in HISTORY.items():
        its, rms = misfit_history(dirs)
        if its:
            ax.plot(its, rms, marker="o", ms=3, lw=1.2,
                    ls="--" if "13.6 km mesh" in label and "KAP03" in label or "4.0 km" in label else "-",
                    label=label)
    ax.set_xlabel("Occam iteration")
    ax.set_ylabel("normalised RMS")
    ax.set_yscale("log")
    ax.axhline(1.0, color="0.5", lw=0.8, ls=":")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.3, which="both")
    save(fig, "misfit_history_mesh_depth.png")


if __name__ == "__main__":
    main()
