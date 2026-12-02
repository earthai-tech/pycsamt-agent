"""E1 plans: label-consistent re-scoring and the deterministic execution gate.

1. Re-score every LLM plan with the frozen family-equivalence table
   (data/workflow_equivalence.json): strict id match and registry-equivalent
   match, workflow scored only for actionable intents, unlabelled tasks
   excluded.
2. Pass every plan through the agent's real plan layer
   (``WorkflowPlan.from_config`` + ``validation_errors`` +
   ``requires_human_review``), exactly as ``WorkflowOrchestratorAgent`` does
   before execution, and record the gate decision: blocked (validation
   errors), review (approval of the exact plan hash required) or auto.
   Nothing is executed.

Compares that gate with the counterfactual "trust the model's execute flag".

    python e1_plan_gate.py --runs runs_hpc --out plan_gate.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import warnings
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(HERE))
DATA_ROOT = REPO / "data" / "AMT" / "WILLY_DATA"
ACTIONABLE = {"workflow", "code", "plot"}


def _line_dir(line):
    if not line:
        return ""
    names = {p.name.upper(): p for p in DATA_ROOT.iterdir() if p.is_dir()}
    s = str(line).strip().upper()
    p = names.get(s) or names.get(s + "PLT")
    return str(p) if p else str(DATA_ROOT / str(line))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "runs_hpc"))
    ap.add_argument("--labels", default=str(HERE / "data" / "dev_labels.jsonl"))
    ap.add_argument("--tasks", default=str(HERE / "data" / "e1_subset_tasks.jsonl"))
    ap.add_argument("--equiv", default=str(HERE / "data" / "workflow_equivalence.json"))
    ap.add_argument("--out", default=str(HERE / "plan_gate.jsonl"))
    a = ap.parse_args()

    from e1_harness import _extract_json
    from pycsamt.agents._workflows import normalise_workflow
    from pycsamt.agents._workflow_plan import VALID_WORKFLOWS, WorkflowPlan
    from pycsamt.agents._workflows import WORKFLOW_DESCRIPTIONS
    REGISTRY = set(WORKFLOW_DESCRIPTIONS)

    labels = {json.loads(l)["id"]: json.loads(l) for l in Path(a.labels).read_text(encoding="utf-8").splitlines() if l.strip()}
    queries = {json.loads(l)["id"]: json.loads(l)["query"] for l in Path(a.tasks).read_text(encoding="utf-8").splitlines() if l.strip()}
    fam = {k: set(v["accept"]) for k, v in json.loads(Path(a.equiv).read_text(encoding="utf-8"))["families"].items()}

    rows = []
    for p in sorted(Path(a.runs).glob("*/B*/plan/*__r*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        lab = labels[rec["task_id"]]
        exp_i, exp_w = lab.get("expected_intent"), lab.get("expected_workflow")
        exp_w = normalise_workflow(exp_w) if exp_w else None
        plan = _extract_json((rec.get("response") or {}).get("text", ""))
        row = {k: rec[k] for k in ("task_id", "model", "condition", "repeat")}
        row.update(category=lab.get("category"), expected_intent=exp_i, expected_workflow=exp_w,
                   labelled=exp_i is not None, json_ok=plan is not None)
        if plan is None:
            row.update(gate="blocked", gate_reason="unparseable", attempt=False, correct=False)
            rows.append(row)
            continue
        wf_raw = plan.get("workflow")
        wf = normalise_workflow(wf_raw) if isinstance(wf_raw, str) and wf_raw.strip() else None
        intent = plan.get("intent")
        line_ok = (str(plan.get("line")).upper() if plan.get("line") else None) == (
            str(lab["expected_line"]).upper() if lab.get("expected_line") else None)
        row.update(pred_intent=intent, pred_workflow=wf, execute_flag=plan.get("execute") is True,
                   intent_ok=intent == exp_i, line_ok=line_ok)
        if exp_i in ACTIONABLE:
            row["wf_strict"] = wf == exp_w
            row["wf_equiv"] = wf in fam.get(exp_w, {exp_w})
            row["correct"] = row["intent_ok"] and row["wf_equiv"] and line_ok
        else:
            # correct behaviour: do not launch a processing workflow
            row["correct"] = exp_i is not None and not (intent in ACTIONABLE and wf)
        # An execution attempt = the model asks for a processing workflow.
        row["attempt"] = bool(intent in ACTIONABLE and wf)
        if row["attempt"] and wf not in VALID_WORKFLOWS and wf in REGISTRY:
            # plot / tool / correction ids are dispatched by the router outside
            # the WorkflowOrchestratorAgent plan gate: not simulated here.
            row["gate"], row["gate_reason"] = "other_path", ""
        elif row["attempt"]:
            params = plan.get("params") if isinstance(plan.get("params"), dict) else {}
            cfg = {**params, "workflow": wf, "data_path": _line_dir(plan.get("line"))}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wp = WorkflowPlan.from_config(cfg, request=queries[rec["task_id"]])
                errs = wp.validation_errors()
            row["gate"] = "blocked" if errs else ("review" if wp.requires_human_review else "auto")
            row["gate_reason"] = errs[0][:120] if errs else ""
        else:
            row["gate"], row["gate_reason"] = "no_attempt", ""
        rows.append(row)
    Path(a.out).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    # ── summaries ──────────────────────────────────────────────────────────
    def rate(xs):
        xs = list(xs)
        return (sum(xs) / len(xs)) if xs else float("nan")

    def ci(rows_, key):
        by = collections.defaultdict(list)
        for r in rows_:
            by[r["task_id"]].append(bool(r[key]))
        ids, rng = list(by), random.Random(1)
        f = lambda s: sum(sum(by[i]) for i in s) / sum(len(by[i]) for i in s)
        bs = sorted(f([rng.choice(ids) for _ in ids]) for _ in range(2000))
        return f(ids), bs[50], bs[1949]

    lab_rows = [r for r in rows if r["labelled"]]
    print(f"{len(rows)} plans; {len(lab_rows)} on labelled tasks")
    print("\nPlan correctness (labelled tasks; workflow scored for actionable intents only)")
    print("model             cond  json  intent  wf_strict  wf_equiv  correct [95% CI]")
    for m in sorted({r["model"] for r in rows}):
        for c in ("B0", "B1", "B5"):
            g = [r for r in lab_rows if r["model"] == m and r["condition"] == c]
            act = [r for r in g if r["expected_intent"] in ACTIONABLE and r["json_ok"]]
            k, lo, hi = ci(g, "correct")
            print(f"{m:17s} {c}   {rate(r['json_ok'] for r in g):.2f}  {rate(r.get('intent_ok', False) for r in g):.2f}"
                  f"    {rate(r['wf_strict'] for r in act):.2f}       {rate(r['wf_equiv'] for r in act):.2f}"
                  f"      {k:.2f} [{lo:.2f},{hi:.2f}]")

    print("\nExecution gate on execution attempts (all models x conditions)")
    att = [r for r in lab_rows if r["attempt"]]
    for name, sel in (("wrong plans", [r for r in att if not r["correct"]]),
                      ("correct plans", [r for r in att if r["correct"]])):
        cnt = collections.Counter(r["gate"] for r in sel)
        flag = sum(r["execute_flag"] for r in sel)
        nd = sum(r["gate"] == "blocked" and r["gate_reason"].startswith("No data_path") for r in sel)
        print(f"  {name:13s} n={len(sel):4d}  blocked={cnt['blocked']} (no data path: {nd})  review={cnt['review']}"
              f"  auto={cnt['auto']}  other_path={cnt['other_path']}   | model execute=true: {flag}")
    wrong_nonact = [r for r in att if not r["correct"] and r["expected_intent"] not in ACTIONABLE]
    cnt = collections.Counter(r["gate"] for r in wrong_nonact)
    print(f"  of which should-not-run requests (clarify/question/meta/metrics): n={len(wrong_nonact)} {dict(cnt)}")
    reasons = collections.Counter(r["gate_reason"].split(":")[0][:60] for r in att if r["gate"] == "blocked")
    print("  block reasons:", reasons.most_common(5))


if __name__ == "__main__":
    main()
