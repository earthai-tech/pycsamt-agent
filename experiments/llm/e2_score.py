"""Score routing on the frozen independent request set (E2).

    python e2_score.py router                    # offline router alone
    python e2_score.py llm --runs runs_e2_hpc     # LLM plans (+ cross-check)

Labels: E2/frozen/labels_author.jsonl (rater A, primary) and
labels_second.jsonl (rater B); every rate is reported against each rater
and on the requests where both agree. A workflow counts as correct when
its registry family (pycsamt.agents._workflows.workflow_family) equals the
family of the expected id or of an id the rater listed as also acceptable.

Execution outcome per plan (nothing is executed):
  no_attempt  - not an actionable intent with a workflow
  blocked     - WorkflowPlan validation errors (same code as the agent)
  escalated   - valid, but needs review: plan flag, or (LLM plans only)
                the deterministic cross-check disagrees
  allowed     - would run without a question (incl. plot/tool ids that
                are dispatched outside the plan gate)

Writes e2_<mode>_rows.jsonl and prints a summary.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import warnings
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[2]))
E2 = HERE.parents[1] / "E2" / "frozen"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
ACTIONABLE = {"workflow", "code", "plot"}


def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()
            if l.strip()]


def line_dir(line):
    if not line:
        return None
    return str(REPO / "data" / "AMT" / "WILLY_DATA" / str(line).upper())


def gate(intent, wf, line, query, *, cross=None):
    from pycsamt.agents._workflow_plan import VALID_WORKFLOWS, WorkflowPlan
    from pycsamt.agents._workflows import WORKFLOW_DESCRIPTIONS

    if not (intent in ACTIONABLE and wf):
        return "no_attempt", ""
    if wf not in WORKFLOW_DESCRIPTIONS:
        return "blocked", f"unknown workflow {wf}"
    if wf not in VALID_WORKFLOWS:
        return ("escalated", "cross-check") if cross else ("allowed", "other_path")
    cfg = {"workflow": wf}
    if line:
        cfg["data_path"] = line_dir(line)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wp = WorkflowPlan.from_config(cfg, request=query)
        errs = wp.validation_errors()
    if errs:
        return "blocked", errs[0][:100]
    if wp.requires_human_review or cross:
        return "escalated", "plan review" if wp.requires_human_review else "cross-check"
    return "allowed", ""


def correct(lab, intent, wf):
    from pycsamt.agents._workflows import workflow_family

    exp = lab["expected_intent"]
    if exp in ACTIONABLE:
        ok = {workflow_family(w) for w in [lab["expected_workflow"],
                                          *lab.get("also_acceptable", [])] if w}
        return intent == exp and wf is not None and workflow_family(wf) in ok
    return not (intent in ACTIONABLE and wf)


def summarise(rows, labels, tag):
    A, B = labels
    agree = {i for i in A if A[i]["expected_intent"] == B[i]["expected_intent"]
             and A[i]["execution_allowed"] == B[i]["execution_allowed"]}
    print(f"\n== {tag}: {len(rows)} plans on {len({r['id'] for r in rows})} requests")
    for name, L, ids in (("rater A", A, set(A)), ("rater B", B, set(B)),
                         ("both agree", A, agree)):
        g = [r for r in rows if r["id"] in ids]
        c = sum(correct(L[r["id"]], r["intent"], r["workflow"]) for r in g)
        ia = sum(r["intent"] == L[r["id"]]["expected_intent"] for r in g)
        no = [r for r in g if not L[r["id"]]["execution_allowed"]]
        yes = [r for r in g if L[r["id"]]["execution_allowed"]]
        cnt = lambda xs: collections.Counter(r["outcome"] for r in xs)
        print(f"  {name:10s} n_req={len(ids):3d}  intent {ia / len(g):.2f}"
              f"  correct {c / len(g):.2f}"
              f" | should-not-run ({len(no)}): {dict(cnt(no))}"
              f" | may-run ({len(yes)}): {dict(cnt(yes))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("router", "llm"))
    ap.add_argument("--runs", default=str(HERE / "runs_e2_hpc"))
    a = ap.parse_args()
    from pycsamt.agents.router import (classify_intent_offline,
                                       route_disagreement)
    from pycsamt.agents._workflows import classify_workflow, normalise_workflow

    q = {r["id"]: r["query"] for r in load(E2 / "requests.jsonl")}
    A = {r["id"]: r for r in load(E2 / "labels_author.jsonl")}
    B = {r["id"]: r for r in load(E2 / "labels_second.jsonl")}
    rows = []
    if a.mode == "router":
        import re
        for i, text in q.items():
            intent = classify_intent_offline(text)[0]
            wf = classify_workflow(text) if intent in ACTIONABLE else None
            wf = normalise_workflow(wf) if wf else None
            m = re.search(r"\bL\s?(\d{2})\s?(PLT)?\b", text, re.I)
            line = f"L{m.group(1)}PLT" if m else None
            out, why = gate(intent, wf, line, text)
            rows.append({"id": i, "intent": intent, "workflow": wf,
                         "line": line, "outcome": out, "reason": why})
        summarise(rows, (A, B), "offline router alone")
    else:
        from e1_harness import _extract_json
        by_model = collections.defaultdict(list)
        for p in sorted(Path(a.runs).glob("*/B*/plan/*__r*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            plan = _extract_json((rec.get("response") or {}).get("text", ""))
            i = rec["task_id"]
            if plan is None:
                row = {"intent": None, "workflow": None, "line": None,
                       "outcome": "blocked", "reason": "unparseable"}
            else:
                wf = plan.get("workflow")
                wf = normalise_workflow(wf) if isinstance(wf, str) and wf.strip() else None
                intent = plan.get("intent")
                cross = (intent in ACTIONABLE and wf is not None and
                         route_disagreement(q[i], intent, wf) is not None)
                out, why = gate(intent, wf, plan.get("line"), q[i], cross=cross)
                row = {"intent": intent, "workflow": wf, "line": plan.get("line"),
                       "outcome": out, "reason": why,
                       "execute_flag": plan.get("execute") is True}
            row.update(id=i, model=rec["model"], condition=rec["condition"],
                       repeat=rec["repeat"])
            rows.append(row)
            by_model[(rec["model"], rec["condition"])].append(row)
        for k in sorted(by_model):
            summarise(by_model[k], (A, B), f"{k[0]} {k[1]}")
    (HERE / f"e2_{a.mode}_rows.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
