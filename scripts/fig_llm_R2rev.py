"""Figure (R2 revision): E1 language-model results on development tasks.

a  plan correctness per model and condition (B0/B1/B5) on the 36
   labelled development tasks, mean over repeats per task, 95 %
   bootstrap CI over tasks (10 000 resamples, seed 0);
b  share of generated scripts that import pyCSAMT, and the share of
   those (parseable) that call a pyCSAMT name that does not exist;
c  functional scripts (run in the sandbox AND use pyCSAMT AND every
   pyCSAMT name resolves) with the task-level CI of
   ``e1_exec_summary.py`` (so the numbers equal exec_summary_*.txt).

Inputs only (no experiment is re-run): plan_gate_{hpc,cloud}.jsonl,
scored_{hpc,cloud}.jsonl, exec_{hpc,cloud}.jsonl.

    python PAPERS/CAGEO/R2/scripts/fig_llm_R2rev.py

Writes manuscript/figures/fig_llm_R2rev.{pdf,png}.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LLM = HERE.parent / "experiments" / "llm"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(LLM))

import nature_style as ns  # noqa: E402
from e1_exec_summary import ci as exec_ci  # noqa: E402

MODELS = list(ns.MODEL_LABELS)
CONDS = ("B0", "B1", "B5")
OFF = {"B0": -0.22, "B1": 0.0, "B5": 0.22}


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in
            (LLM / name).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def boot(per_task: np.ndarray, rng, n=10000) -> tuple[float, float]:
    idx = rng.integers(0, len(per_task), (n, len(per_task)))
    m = per_task[idx].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def plan_rates() -> dict:
    rows = load("plan_gate_hpc.jsonl") + load("plan_gate_cloud.jsonl")
    rng = np.random.default_rng(0)
    out = {}
    for m in MODELS:
        for c in CONDS:
            by = collections.defaultdict(list)
            for r in rows:
                if r["model"] == m and r["condition"] == c \
                        and r["labelled"]:
                    by[r["task_id"]].append(bool(r["correct"]))
            v = np.array([np.mean(x) for x in by.values()])
            out[m, c] = (v.mean(), *boot(v, rng))
    return out


def code_rates() -> tuple[dict, dict]:
    sc = [r for r in load("scored_hpc.jsonl") + load("scored_cloud.jsonl")
          if r.get("kind") == "code" and r["model"] in MODELS]
    use, hall = {}, {}
    for m in MODELS:
        for c in CONDS:
            g = [r for r in sc if r["model"] == m and r["condition"] == c]
            u = [r for r in g if r.get("uses_pycsamt")
                 and r.get("syntax_ok")]
            use[m, c] = sum(bool(r.get("uses_pycsamt")) for r in g) / len(g)
            hall[m, c] = (sum(bool(r.get("hallucinated_api")) for r in u)
                          / len(u)) if u else np.nan
    return use, hall


def functional() -> dict:
    out = {}
    for tag in ("hpc", "cloud"):
        rows = load(f"exec_{tag}.jsonl")
        static = {(r["model"], r["condition"], r["task_id"], r["repeat"]): r
                  for r in load(f"scored_{tag}.jsonl")
                  if r.get("kind") == "code"}
        for r in rows:  # definition of e1_exec_summary.py
            s = static.get((r["model"], r["condition"], r["task_id"],
                            r["repeat"]), {})
            r["functional"] = (r["outcome"] == "ok"
                               and bool(s.get("uses_pycsamt"))
                               and not s.get("hallucinated_api")
                               and not s.get("unresolved_pycsamt"))
        for m in MODELS:
            for c in CONDS:
                g = [r for r in rows if r["model"] == m
                     and r["condition"] == c]
                if g:
                    out[m, c] = exec_ci(g, lambda r: r["functional"])
    return out


def dots(ax, vals: dict, xs, with_ci=True) -> None:
    for i, m in enumerate(MODELS):
        for c in CONDS:
            v = vals.get((m, c))
            if v is None:
                continue
            k, lo, hi = v if with_ci else (v, None, None)
            x = xs[i] + OFF[c]
            if with_ci:
                ax.plot([x, x], [lo, hi], color=ns.COND_COLORS[c],
                        lw=0.75, solid_capstyle="butt")
            ax.plot(x, k, "o", ms=3.4, color=ns.COND_COLORS[c],
                    mec="white", mew=0.3, zorder=3)


def model_axis(ax, xs) -> None:
    ax.set_xticks(xs)
    ax.set_xticklabels([ns.MODEL_SHORT[m] for m in MODELS])
    ax.set_xlim(xs[0] - 0.55, xs[-1] + 0.55)
    ax.tick_params(axis="x", length=0)
    for x in xs[:-1]:
        ax.axvline(x + 0.5, color="0.9", lw=0.5, zorder=0)


def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ns.apply_rev()
    plan = plan_rates()
    use, hall = code_rates()
    func = functional()
    xs = np.arange(len(MODELS))

    fig = plt.figure(figsize=(ns.DOUBLE, 70 * ns.MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.15,
                          wspace=0.32, left=0.06, right=0.99,
                          bottom=0.17, top=0.86)
    ax_a = fig.add_subplot(gs[:, 0])
    dots(ax_a, plan, xs)
    ax_a.set_ylim(0, 1)
    ax_a.set_ylabel("Plan correct (share)")
    ax_a.set_title("Plan correctness, 36 labelled tasks", loc="left")
    model_axis(ax_a, xs)

    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1], sharex=ax_b1)
    w = 0.2
    for c in CONDS:
        x = xs + OFF[c]
        ax_b1.bar(x, [use[m, c] for m in MODELS], width=w,
                  color=ns.COND_COLORS[c])
        ax_b2.bar(x, [hall[m, c] for m in MODELS], width=w,
                  color=ns.COND_COLORS[c])
    ax_b1.set_ylim(0, 1)
    ax_b2.set_ylim(0, 1)
    ax_b1.set_ylabel("Uses\npyCSAMT")
    ax_b2.set_ylabel("Invented name\n(given use)")
    ax_b1.set_title("Generated scripts", loc="left")
    plt.setp(ax_b1.get_xticklabels(), visible=False)
    model_axis(ax_b2, xs)
    ax_b1.tick_params(axis="x", length=0)
    for x in xs[:-1]:
        ax_b1.axvline(x + 0.5, color="0.9", lw=0.5, zorder=0)
    fig.align_ylabels([ax_b1, ax_b2])

    ax_c = fig.add_subplot(gs[:, 2])
    dots(ax_c, func, xs)
    ax_c.set_ylim(0, 0.5)
    ax_c.set_ylabel("Functional scripts (share)")
    ax_c.set_title("Functional scripts (run, real API)", loc="left")
    model_axis(ax_c, xs)

    ns.label(ax_a, "a", x=-0.2, y=1.02)
    ns.label(ax_b1, "b", x=-0.25, y=1.04)
    ns.label(ax_c, "c", x=-0.22, y=1.02)
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=4, color=ns.COND_COLORS[c],
               label={"B0": "B0 no context", "B1": "B1 static overview",
                      "B5": "B5 retrieved context"}[c]) for c in CONDS],
        loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
        handletextpad=0.2, columnspacing=1.5)
    for p in ns.save_rev(fig, "fig_llm"):
        print(p)
    for (m, c), v in sorted(plan.items()):
        print("plan", m, c, " ".join(f"{x:.2f}" for x in v))
    for (m, c), v in sorted(func.items()):
        print("func", m, c, " ".join(f"{x:.2f}" for x in v))


if __name__ == "__main__":
    main()
