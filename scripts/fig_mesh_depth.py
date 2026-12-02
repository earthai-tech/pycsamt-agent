"""Figure: Occam2D misfit history with shallow and deep meshes.

L26 (Baohuashan AMT) and KAP03 (SAMTEX long-period MT), each with a mesh
shallower than the Bostick depth of the longest period and with a deep
mesh. Single-column, Nature-style.

    python PAPERS/CAGEO/R2/scripts/fig_mesh_depth.py

Writes manuscript/figures/fig_mesh_depth.{png,pdf}.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R2 = HERE.parent
sys.path.insert(0, str(HERE))

import nature_style as ns  # noqa: E402
from fig_field_occam import misfit_history  # noqa: E402

F = R2 / "experiments" / "field"
# panel -> (Bostick depth, [(mesh depth label, dirs, shallow?)])
RUNS = {
    "L26": ("4.8 km", [
        ("4.0 km", [F / "baohuashan_L26/manual/occam"], True),
        ("13.6 km",
         [F / "baohuashan_L26/sensitivity/S3_deep_mesh/occam"], False)]),
    "KAP03": ("374 km", [
        ("13.6 km", [F / "kap03/pycsamt_manual/occam"], True),
        ("400 km", [F / "kap03/pycsamt_deep/occam",
                    F / "kap03/pycsamt_deep_cont"], False)]),
}


def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ns.apply()
    c = ns.OKABE_ITO
    col = {True: c["vermillion"], False: c["blue"]}
    fig, axes = plt.subplots(1, 2, figsize=(ns.SINGLE, 50 * ns.MM))
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.2, top=0.8,
                        wspace=0.35)
    for ax, (panel, (bostick, runs)), letter in zip(
            axes, RUNS.items(), "ab"):
        for lab, dirs, shallow in runs:
            its, rms = misfit_history(dirs)
            ax.plot(its, rms, lw=0.9, color=col[shallow],
                    ls="--" if shallow else "-")
            ax.text(its[-1], rms[-1], f" {lab}", color=col[shallow],
                    fontsize=5.5, va="center", ha="left")
        ax.set_ylim(0, None)
        ax.axhline(1.0, color="0.5", lw=0.5, ls=":")
        ax.set_xlabel("Iteration")
        ax.set_title(f"{panel} (Bostick depth {bostick})", loc="left",
                     fontsize=6.5)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.25)
        ns.label(ax, letter, x=-0.28, y=1.03)
    axes[0].set_ylabel("Normalised RMS")
    fig.legend(handles=[
        Line2D([], [], color=col[True], ls="--", lw=0.9,
               label="mesh shallower than Bostick depth"),
        Line2D([], [], color=col[False], lw=0.9, label="deep mesh")],
        loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0))
    ns.save(fig, R2 / "manuscript" / "figures" / "fig_mesh_depth")


if __name__ == "__main__":
    main()
