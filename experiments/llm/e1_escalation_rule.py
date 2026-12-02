"""Measure a dual-route escalation rule on the E1 plans (no new LLM calls).

Rule (shipped as pycsamt.agents.router.route_disagreement): an LLM route is
escalated to CLARIFY when the deterministic offline route disagrees on the
intent, or names an analysis of a different family (code_gen and no-match
never constrain the workflow).
Caveat: the offline router was developed on the 240 development requests,
which include the 40 E1 tasks, so its agreement here is optimistic; the
held-out test set (E2) is the real test.

    python e1_escalation_rule.py --gate plan_gate_hpc.jsonl
"""
from __future__ import annotations
import argparse, collections, json
from pathlib import Path
HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default=str(HERE / "plan_gate_hpc.jsonl"))
    ap.add_argument("--tasks", default=str(HERE / "data" / "e1_subset_tasks.jsonl"))
    ap.add_argument("--labels", default=str(HERE / "data" / "dev_labels.jsonl"))
    ap.add_argument("--equiv", default=str(HERE / "data" / "workflow_equivalence.json"))
    a = ap.parse_args()
    from pycsamt.agents.router import classify_intent_offline
    from pycsamt.agents._workflows import classify_workflow, normalise_workflow
    fam = json.loads(Path(a.equiv).read_text(encoding="utf-8"))["families"]
    to_fam = {w: f for f, v in fam.items() for w in v["accept"]}
    family = lambda w: to_fam.get(w, w)
    q = {json.loads(l)["id"]: json.loads(l)["query"] for l in Path(a.tasks).read_text(encoding="utf-8").splitlines() if l.strip()}
    L = {json.loads(l)["id"]: json.loads(l) for l in Path(a.labels).read_text(encoding="utf-8").splitlines() if l.strip()}
    from pycsamt.agents.router import route_disagreement
    lab = [t for t in q if L[t].get("expected_intent")]
    print("offline router intent accuracy on the 36 labelled tasks:",
          round(sum(classify_intent_offline(q[t])[0] == L[t]["expected_intent"] for t in lab) / len(lab), 3))
    rows = [json.loads(l) for l in Path(a.gate).read_text(encoding="utf-8").splitlines()]
    att = [r for r in rows if r["labelled"] and r["attempt"]]
    for r in att:  # the shipped rule (pycsamt.agents.router.route_disagreement)
        r["disagree"] = route_disagreement(q[r["task_id"]], r["pred_intent"], r["pred_workflow"]) is not None
    def show(name, sel):
        c = collections.Counter((r["gate"], r["disagree"]) for r in sel)
        print(f"{name}: n={len(sel)}")
        for g in ("auto", "other_path", "blocked"):
            n = c[(g, True)] + c[(g, False)]
            if n:
                print(f"   {g:10s} {n:4d}  -> escalated by rule {c[(g, True)]:4d}  still passes {c[(g, False)]:4d}")
    show("WRONG plans", [r for r in att if not r["correct"]])
    show("CORRECT plans", [r for r in att if r["correct"]])
    leak = [r for r in att if not r["correct"] and r["gate"] in ("auto", "other_path") and not r["disagree"]]
    print("wrong plans that still pass:", collections.Counter((r["expected_intent"], r["expected_workflow"], r["pred_intent"], r["pred_workflow"]) for r in leak).most_common(8))


if __name__ == "__main__":
    main()
