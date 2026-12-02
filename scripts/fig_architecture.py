"""Figure: architecture of pyCSAMT-Agent (Eq. pipeline, Algorithm 1).

q -> R -> P -> V, X -> G -> E -> (Y, Pi), with the exits that stop a
request before execution and the provenance record written at every
stage. Only the planner may call a language model.

    python PAPERS/CAGEO/R2/scripts/fig_architecture.py

Writes manuscript/figures/fig_architecture.{png,pdf}.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R2 = HERE.parent
sys.path.insert(0, str(HERE))

import nature_style as ns  # noqa: E402

DET_FC, DET_EC = "#E8F1F8", "#0072B2"  # deterministic stages
LLM_FC, LLM_EC = "#FCEBD9", "#D55E00"  # language-model stage
EXIT_FC, EXIT_EC = "#F2F2F2", "#7F7F7F"  # stop / exit states
OUT_FC, OUT_EC = "#E3F4EE", "#009E73"  # outputs


def box(ax, x, y, w, h, title, body, fc, ec, sym=None):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fc, ec=ec, lw=0.7))
    head = title if sym is None else f"{title}  {sym}"
    ax.text(x, y + h / 2 - 2.4, head, ha="center", va="top",
            fontsize=6.5, fontweight="bold", color="k")
    ax.text(x, y + h / 2 - 6.8, body, ha="center", va="top",
            fontsize=5.3, linespacing=1.25, color="0.15")


def arrow(ax, p0, p1, ls="-", color="k", text=None, tpos=0.5,
          toff=(0, 1.6), ha="center", conn="arc3"):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=color,
                                ls=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=6, connectionstyle=conn))
    if text:
        x = p0[0] + tpos * (p1[0] - p0[0]) + toff[0]
        y = p0[1] + tpos * (p1[1] - p0[1]) + toff[1]
        ax.text(x, y, text, ha=ha, va="bottom", fontsize=5.0,
                color=color, style="italic")


def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    ns.apply()
    W, H = 183.0, 70.0  # mm, drawn in mm units
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    y, h, w = 49.0, 20.0, 18.4
    xs = [12.5, 35.5, 58.5, 81.5, 104.5, 127.5, 150.5, 172.0]
    stages = [
        ("Request", "q", "natural-language\nrequest, data\npaths, settings",
         DET_FC, DET_EC),
        ("Retrieve", r"$\mathcal{R}$", "BM25 + symbol,\nworkflow, recipe\n"
         "boosts; RRF\n" r"index $\mathcal{B}$, hash $H_\mathcal{B}$",
         DET_FC, DET_EC),
        ("Plan", r"$\mathcal{P}$", "LLM or offline\nparser: intent $I$,"
         "\ntyped plan $P$\n(workflow, data,\nparameters)",
         LLM_FC, LLM_EC),
        ("Validate", r"$\mathcal{V}$", "schema, registry\n"
         r"$\Gamma(w)$, data" "\npaths, parameter\nranges",
         DET_FC, DET_EC),
        ("Cross-check", r"$\mathcal{X}$", "deterministic\nroute vs plan;\n"
         "disagreement\n" r"$\rightarrow$ risk flag, $h=1$",
         DET_FC, DET_EC),
        ("Gate", r"$\mathcal{G}$", "review required\n" r"($h=1$): approval"
         "\nbound to plan\n" r"hash $H(P^\star)$", DET_FC, DET_EC),
        ("Execute", r"$\mathcal{E}$", "registered tools\n"
         r"$a_1,\ldots,a_{M_w}$;" "\nrequired step\nfails " r"$\rightarrow$"
         " stop", DET_FC, DET_EC),
        ("Outputs", r"$(Y,\Pi)$", "files, figures,\nmodels; manifests"
         "\nand provenance\nrecord", OUT_FC, OUT_EC),
    ]
    for x, (t, s, b, fc, ec) in zip(xs, stages, strict=True):
        box(ax, x, y, w, h, t, b, fc, ec, s)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        arrow(ax, (x0 + w / 2, y), (x1 - w / 2, y))
    lab = [(1, r"$C_q$"), (2, r"$P$"), (3, r"$P^\star$"),
           (4, r"$P^\star$"), (5, r"$P^\star_{\mathrm{ok}}$")]
    for i, t in lab:
        xm = 0.5 * (xs[i] + xs[i + 1])
        ax.text(xm, y + 0.8, t, ha="center", va="bottom", fontsize=5.5)

    # Exits (nothing executed).
    ye, he = 25.0, 10.0
    exits = [
        (xs[2], "Answer, script draft\nor question", r"$I\notin$"
         "{workflow, plot}"),
        (xs[3], "failed", "with the\nvalidation errors"),
        (xs[5], "needs_review", r"returns $P^\star$ to the user"),
        (xs[6], "failed", "with the tool trace"),
    ]
    for x, t, cond in exits:
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, ye - he / 2), w, he,
            boxstyle="round,pad=0,rounding_size=1.0", fc=EXIT_FC,
            ec=EXIT_EC, lw=0.6, ls=(0, (2, 1))))
        ax.text(x, ye + 1.8, t, ha="center", va="center",
                fontsize=5.6 if "\n" not in t else 5.0,
                fontweight="bold", color="0.25",
                family="monospace" if "_" in t or t == "failed"
                else None)
        ax.text(x, ye - 2.6, cond, ha="center", va="center",
                fontsize=4.9, color="0.3")
        arrow(ax, (x, y - h / 2), (x, ye + he / 2), color="0.35",
              ls=(0, (2, 1)))
    # Approval loop: user approves the exact plan hash, back to the gate.
    xg = xs[5]
    arrow(ax, (xg + w / 2 - 1.5, ye + he / 2),
          (xg + w / 2 - 1.5, y - h / 2), color=ns.OKABE_ITO["green"],
          conn="arc3")
    ax.text(xg + w / 2 - 0.6, 34.5, "approve\n" r"$H(P^\star)$",
            ha="left", va="center", fontsize=4.9,
            color=ns.OKABE_ITO["green"], style="italic")

    # Provenance band.
    yp, hp = 7.0, 9.0
    ax.add_patch(FancyBboxPatch(
        (xs[0] - w / 2, yp - hp / 2), xs[-1] + 9.5 - (xs[0] - w / 2), hp,
        boxstyle="round,pad=0,rounding_size=1.0", fc="white",
        ec=OUT_EC, lw=0.7))
    ax.text(xs[0] - w / 2 + 2, yp,
            r"$\mathbf{Provenance\ record}$ $\Pi$, written for every request:"
            "\n"
            r"request $q$ · language calls $\mathcal{L}$ (provider, model, "
            r"prompts, settings, response) · context $C_q$ · corpus hash "
            r"$H_\mathcal{B}$ · plan $P^\star$ and hash $H(P^\star)$ · "
            r"approvals $\mathcal{A}$ · tool trace $\mathcal{T}$ · "
            "environment · input/output manifests",
            ha="left", va="center", fontsize=5.2, linespacing=1.5)

    # Key.
    kx, ky = xs[0] - w / 2, 66.5
    for i, (fc, ec, t) in enumerate((
            (DET_FC, DET_EC, "deterministic"),
            (LLM_FC, LLM_EC, "language model (optional; offline parser "
             "otherwise)"),
            (EXIT_FC, EXIT_EC, "stop: nothing executed"))):
        x0 = kx + [0, 26, 92][i]
        ax.add_patch(FancyBboxPatch((x0, ky - 1.4), 4, 2.8,
                                    boxstyle="round,pad=0,"
                                    "rounding_size=0.5",
                                    fc=fc, ec=ec, lw=0.6,
                                    ls="-" if i < 2 else (0, (2, 1))))
        ax.text(x0 + 5.5, ky, t, va="center", fontsize=5.5)
    ns.save(fig, R2 / "manuscript" / "figures" / "fig_architecture")


if __name__ == "__main__":
    main()
