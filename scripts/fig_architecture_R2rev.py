"""Figure (R2 revision): architecture of pyCSAMT-Agent.

Same boxes and arrows as ``fig_architecture.py`` (request -> retrieve ->
plan -> validate -> cross-check -> gate -> execute -> outputs, dashed
exits where nothing is executed, provenance strip), redrawn for print
at 183 mm: all text >= 6.5 pt, shorter box text, the language-model
step in the accent colour, deterministic steps neutral, stops grey.

    python PAPERS/CAGEO/R2/scripts/fig_architecture_R2rev.py

Writes manuscript/figures/fig_architecture_R2rev.{pdf,png}.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nature_style as ns  # noqa: E402

DET_FC, DET_EC = "white", ns.NEUTRAL_EC
LLM_FC, LLM_EC = "#FBE8C8", ns.LLM_ACCENT
STOP_FC, STOP_EC = "#F2F2F2", ns.STOP_EC
TITLE, BODY, SMALL = 7.0, 6.5, 6.5
DASH = (0, (2.5, 1.5))


def box(ax, x, y, w, h, title, body, fc, ec, lw=0.75, ls="-"):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x, y + h / 2 - 2.0, title, ha="center", va="top",
            fontsize=TITLE, fontweight="bold")
    ax.text(x, y + h / 2 - 6.4, body, ha="center", va="top",
            fontsize=BODY, linespacing=1.2, color="0.15")


def arrow(ax, p0, p1, color="k", ls="-"):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="-|>", lw=0.75, color=color,
                                ls=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=7))


def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    ns.apply_rev()
    W, H = 183.0, 78.0
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    y, h, w = 52.0, 19.0, 18.4
    x0, dx = 11.4, 22.88
    xs = [x0 + i * dx for i in range(8)]
    stages = [
        (r"Request $q$", "text request,\ndata, settings", False),
        (r"Retrieve $\mathcal{R}$", "BM25 + boosts,\nRRF fusion;\n"
         r"hash $H_\mathcal{B}$", False),
        (r"Plan $\mathcal{P}$", "LLM or offline\nparser; intent $I$,\n"
         "typed plan $P$", True),
        (r"Validate $\mathcal{V}$", "schema,\nregistry, paths,\n"
         "param. ranges", False),
        (r"Cross-check $\mathcal{X}$", "route vs plan;\nmismatch\n"
         r"$\rightarrow$ $h{=}1$", False),
        (r"Gate $\mathcal{G}$", r"if $h{=}1$: user" "\napproval of\n"
         r"hash $H(P^\star)$", False),
        (r"Execute $\mathcal{E}$", "registered\ntools; stop if\n"
         "a step fails", False),
        ("Outputs", r"$(Y,\Pi)$: files," "\nfigures, models,\n"
         "manifests", False),
    ]
    for x, (t, b, llm) in zip(xs, stages, strict=True):
        box(ax, x, y, w, h, t, b, LLM_FC if llm else DET_FC,
            LLM_EC if llm else DET_EC, lw=1.0 if llm else 0.75)
    for xa, xb in zip(xs[:-1], xs[1:]):
        arrow(ax, (xa + w / 2, y), (xb - w / 2, y))
    for i, t in [(1, r"$C_q$"), (2, r"$P$"), (3, r"$P^\star$"),
                 (4, r"$P^\star$"), (5, r"$P^\star_{\mathrm{ok}}$")]:
        ax.text(0.5 * (xs[i] + xs[i + 1]), y + 1.0, t, ha="center",
                va="bottom", fontsize=7)

    # Exits: nothing is executed.
    ye, he = 25.0, 11.0
    exits = [(2, "answer, script\nor question", "no run intent"),
             (3, "failed", "validation errors"),
             (5, "needs_review", r"$P^\star$ to the user"),
             (6, "failed", "tool trace")]
    for i, t, cond in exits:
        x = xs[i]
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, ye - he / 2), w, he,
            boxstyle="round,pad=0,rounding_size=1.0", fc=STOP_FC,
            ec=STOP_EC, lw=0.75, ls=DASH))
        two = "\n" in t
        ax.text(x, ye + (1.2 if two else 2.0), t, ha="center",
                va="center", fontsize=SMALL, fontweight="bold",
                color="0.25", linespacing=1.1,
                family="monospace" if not two else None)
        ax.text(x, ye - (3.4 if two else 2.4), cond, ha="center",
                va="center", fontsize=SMALL, color="0.3")
        arrow(ax, (x, y - h / 2), (x, ye + he / 2), color=STOP_EC,
              ls=DASH)
    # Approval loop back to the gate.
    xg = xs[5] + w / 2 - 2.0
    arrow(ax, (xg, ye + he / 2), (xg, y - h / 2), color="k")
    ax.text(xg + 1.0, 0.5 * (ye + he / 2 + y - h / 2), "approve\n"
            r"$H(P^\star)$", ha="left", va="center", fontsize=SMALL,
            style="italic")

    # Provenance strip.
    yp, hp = 7.5, 10.0
    left, right = xs[0] - w / 2, xs[-1] + w / 2
    ax.add_patch(FancyBboxPatch(
        (left, yp - hp / 2), right - left, hp,
        boxstyle="round,pad=0,rounding_size=1.0", fc="white",
        ec=DET_EC, lw=0.75))
    ax.text(left + 2.5, yp + 2.0,
            r"$\mathbf{Provenance\ record\ \Pi}$, written for every "
            "request", ha="left", va="center", fontsize=7)
    ax.text(left + 2.5, yp - 2.2,
            r"request $q$ · LLM calls $\mathcal{L}$ · context $C_q$ · "
            r"corpus hash $H_\mathcal{B}$ · plan $P^\star$, hash "
            r"$H(P^\star)$ · approvals $\mathcal{A}$ · tool trace "
            r"$\mathcal{T}$ · environment · input/output manifests",
            ha="left", va="center", fontsize=BODY)

    # Key.
    ky = 72.5
    items = ((DET_FC, DET_EC, "-", "deterministic step"),
             (LLM_FC, LLM_EC, "-", "language model (optional; offline "
              "parser otherwise)"),
             (STOP_FC, STOP_EC, DASH, "stop: nothing executed"))
    kx = left
    for fc, ec, ls, t in items:
        ax.add_patch(FancyBboxPatch((kx, ky - 1.5), 5, 3.0,
                                    boxstyle="round,pad=0,"
                                    "rounding_size=0.5",
                                    fc=fc, ec=ec, lw=0.75, ls=ls))
        txt = ax.text(kx + 6.5, ky, t, va="center", fontsize=7)
        kx += 6.5 + len(t) * 1.25 + 8
    del txt
    for p in ns.save_rev(fig, "fig_architecture"):
        print(p)


if __name__ == "__main__":
    main()
