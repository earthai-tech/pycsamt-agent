"""Figure (R2 revision): Occam2D misfit history, shallow vs deep mesh.

Same data as ``fig_mesh_depth.py`` (L26 Baohuashan AMT, KAP03 SAMTEX
long-period MT), single column (89 mm), panels stacked, log RMS axis,
curves labelled directly, target RMS = 1 marked.

    python PAPERS/CAGEO/R2/scripts/fig_mesh_depth_R2rev.py

Writes manuscript/figures/fig_mesh_depth_R2rev.{pdf,png}.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nature_style as ns  # noqa: E402
from fig_field_occam import misfit_history  # noqa: E402
from fig_mesh_depth import RUNS  # noqa: E402


def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter

    ns.apply_rev()
    c = ns.OKABE_ITO
    col = {True: c["vermillion"], False: c["blue"]}
    fig, axes = plt.subplots(2, 1, figsize=(ns.SINGLE, 105 * ns.MM),
                             sharex=True)
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.1, top=0.95,
                        hspace=0.32)
    for ax, (panel, (bostick, runs)), letter in zip(
            axes, RUNS.items(), "ab"):
        for lab, dirs, shallow in runs:
            its, rms = misfit_history(dirs)
            ax.plot(its, rms, color=col[shallow], lw=0.75,
                    ls="--" if shallow else "-", marker="o", ms=2,
                    mew=0)
            kind = "shallow mesh" if shallow else "deep mesh"
            ax.annotate(f"{kind} ({lab}): {rms[-1]:.2f}",
                        (its[-1], rms[-1]),
                        xytext=(-2, 6) if shallow else (4, 0),
                        textcoords="offset points",
                        va="bottom" if shallow else "center",
                        ha="left", color=col[shallow])
        ax.set_yscale("log")
        ax.set_ylim(0.8, 16)
        ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.axhline(1.0, color="0.45", lw=0.5, ls=":")
        ax.text(1, 1.06, "target RMS = 1", color="0.35", va="bottom")
        ax.set_ylabel("Normalised RMS")
        ax.set_title(f"{panel}: Bostick depth of longest period "
                     f"{bostick}", loc="left")
        ns.label(ax, letter, x=-0.16, y=1.02)
    axes[1].set_xlim(0, 52)
    axes[1].set_xticks([0, 10, 20, 30])
    axes[1].set_xlabel("Iteration")
    for p in ns.save_rev(fig, "fig_mesh_depth"):
        print(p)


if __name__ == "__main__":
    main()
