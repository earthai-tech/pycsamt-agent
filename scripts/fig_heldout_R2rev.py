"""Figure (R2 revision): development (E1) vs independent (E2) requests.

a  forest plot of the paired B5 - B0 difference in plan correctness
   per model, 95 % CI, development (``paired_summary.json``) and
   independent requests (adjudicated labels; local models from
   ``e2_adjudicated_stats.txt``, gemma-4-31b-it from
   ``e2_adjudicated_stats_cloud.txt``), zero line;
b  gate outcome of WRONG plans that asked to execute (blocked /
   escalated / allowed), stacked horizontal bars;
c  the same for CORRECT plans (allowed / escalated / blocked).

Gate on development plans: as ``e1_escalation_rule.py`` (validator
block from ``plan_gate_*.jsonl``, else escalated when the shipped
``route_disagreement`` cross-check fires, else allowed). Independent:
outcomes of ``e2_score.py llm`` (``e2_llm_rows_hpc.jsonl`` for the
local models, ``e2_llm_rows_cloud.jsonl`` for gemma-4-31b-it) against
the adjudicated labels (``E2/frozen/labels_adjudicated.jsonl``). Both
pooled over B0 and B5.

    python PAPERS/CAGEO/R2/scripts/fig_heldout_R2rev.py

Writes manuscript/figures/fig_heldout_R2rev.{pdf,png,svg,eps}.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LLM = HERE.parent / "experiments" / "llm"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(LLM))

import nature_style as ns  # noqa: E402

MODELS = list(ns.MODEL_LABELS)
LOCAL = MODELS[:3]
OUTS = ("blocked", "escalated", "allowed")


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in
            (LLM / name).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def dev_diffs() -> dict:
    d = json.loads((LLM / "paired_summary.json").read_text())
    return {r["model"]: (r["diff"], *r["ci95"])
            for r in d["plan_correct"] if r["comparison"] == "B5 vs B0"}


def indep_diffs(path: Path) -> dict:
    txt = path.read_text(encoding="utf-8")
    sec = txt.split("GATE")[0]  # adjudicated labels
    pat = re.compile(r"^(\S+)\s+B5-B0 paired on (\d+) req: ([+-][\d.]+)"
                     r" \[([+-][\d.]+), ([+-][\d.]+)\]", re.M)
    return {m: (float(a), float(lo), float(hi), int(n))
            for m, n, a, lo, hi in pat.findall(sec)}


def dev_gate() -> dict:
    from pycsamt.agents.router import route_disagreement

    q = {json.loads(line)["id"]: json.loads(line)["query"] for line in
         (LLM / "data" / "e1_subset_tasks.jsonl").read_text(
             encoding="utf-8").splitlines() if line.strip()}
    rows = load("plan_gate_hpc.jsonl") + load("plan_gate_cloud.jsonl")
    out = {}
    for r in rows:
        if not (r["labelled"] and r["attempt"]
                and r["condition"] in ("B0", "B5")):
            continue
        if r["gate"] == "blocked":
            o = "blocked"
        elif route_disagreement(q[r["task_id"]], r["pred_intent"],
                                r["pred_workflow"]) is not None:
            o = "escalated"
        else:
            o = "allowed"
        out.setdefault((r["model"], bool(r["correct"])),
                       collections.Counter())[o] += 1
    return out


def indep_gate() -> dict:
    from e2_score import E2, correct

    A = {r["id"]: r for r in load(E2 / "labels_adjudicated.jsonl")}
    out = {}
    for r in (load("e2_llm_rows_hpc.jsonl")
              + load("e2_llm_rows_cloud.jsonl")):
        if r["outcome"] == "no_attempt":
            continue
        ok = bool(correct(A[r["id"]], r["intent"], r["workflow"]))
        out.setdefault((r["model"], ok),
                       collections.Counter())[r["outcome"]] += 1
    return out


def gate_panel(ax, dev, ind, ok: bool, ylabels: bool = True) -> None:
    order = ("allowed", "escalated", "blocked") if ok else OUTS
    cols = dict(ns.OUTCOME_COLORS)
    if ok:
        cols["allowed"] = ns.OUTCOME_COLORS["allowed_ok"]
    labels, y = [], 0
    ys = []
    for m in LOCAL + ["gemma-4-31b-it"]:
        for tag, src in (("dev.", dev), ("indep.", ind)):
            c = src[(m, ok)]
            ys.append(y)
            labels.append(f"{ns.MODEL_SHORT[m].replace(chr(10), ' ')}"
                          f", {tag}")
            n = sum(c.values())
            left = 0.0
            for o in order:
                w = c[o] / n
                ax.barh(y, w, left=left, height=0.72,
                        color=cols[o], lw=0)
                if w >= 0.09:
                    ax.text(left + w / 2, y, f"{100 * w:.0f}",
                            ha="center", va="center", fontsize=6.5,
                            color="white" if o != "escalated"
                            else "k")
                left += w
            ax.text(1.01, y, f"{n}", va="center", fontsize=6.5,
                    color="0.35")
            y += 1
        y += 0.5
    ax.set_yticks(ys)
    ax.set_yticklabels(labels if ylabels else [])
    ax.set_ylim(ys[-1] + 0.8, -0.8)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "50", "100"])
    ax.set_xlabel("Share of plans (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.text(1.01, -0.65, "n", fontsize=6.5, color="0.35",
            va="bottom")
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=cols[o], label=o) for o in order],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              handlelength=1.0, handletextpad=0.4, columnspacing=1.0,
              borderaxespad=0.6)


def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ns.apply_rev()
    dev = dev_diffs()
    ind = indep_diffs(LLM / "e2_adjudicated_stats.txt")
    ind.update(indep_diffs(LLM / "e2_adjudicated_stats_cloud.txt"))
    dg, ig = dev_gate(), indep_gate()

    fig = plt.figure(figsize=(ns.DOUBLE, 82 * ns.MM))
    W, B, T = 183.0, 0.14, 0.8  # positions in mm across the width

    def axes_mm(x0, x1):
        return fig.add_axes([x0 / W, B, (x1 - x0) / W, T - B])

    ax = axes_mm(19, 54)
    for i, m in enumerate(MODELS):
        col = ns.MODEL_COLORS[m]
        for dy, src, filled in ((-0.15, dev, False), (0.15, ind, True)):
            k, lo, hi = src[m][:3]
            ax.plot([lo, hi], [i + dy] * 2, color=col, lw=0.9)
            ax.plot(k, i + dy, "o", ms=4, color=col,
                    mfc=col if filled else "white", mew=0.9)
    ax.axvline(0, color="0.3", lw=0.5)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([ns.MODEL_SHORT[m].replace("\n", " ")
                        for m in MODELS])
    ax.set_ylim(len(MODELS) - 0.4, -0.6)
    ax.set_xlim(-0.45, 0.3)
    ax.set_xlabel("B5 − B0 plan correctness\n(paired, 95% CI)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[
        Line2D([], [], marker="o", color="0.3", mfc="white", ms=4,
               label="development (36 tasks)"),
        Line2D([], [], marker="o", color="0.3", ms=4,
               label="independent (120 req.,\nadjudicated labels)")],
        loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=1,
        borderaxespad=0.6, handletextpad=0.3)

    ax_b = axes_mm(87, 128)
    gate_panel(ax_b, dg, ig, ok=False)
    ax_b.set_title("Wrong plans that asked to run", loc="left",
                   pad=30)
    ax_c = axes_mm(137, 175)
    gate_panel(ax_c, dg, ig, ok=True, ylabels=False)
    ax_c.set_title("Correct plans that asked to run", loc="left",
                   pad=30)
    ns.label(ax, "a", x=-0.5, y=1.2)
    ns.label(ax_b, "b", x=-0.74, y=1.2)
    ns.label(ax_c, "c", x=-0.12, y=1.2)
    for p in ns.save_rev(fig, "fig_heldout"):
        print(p)
    for k in sorted(dg):
        print("dev", k, dict(dg[k]))
    for k in sorted(ig):
        print("ind", k, dict(ig[k]))


if __name__ == "__main__":
    main()
