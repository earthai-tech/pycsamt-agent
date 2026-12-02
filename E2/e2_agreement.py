"""E2 inter-rater agreement (author A1 vs blind second rater), before adjudication.

    python e2_agreement.py --second returned/E2_second_rater_workbook_<name>.xlsx --rater R2

Writes frozen/labels_second.jsonl (refuses to overwrite) and agreement.json:
exact agreement and Cohen's kappa for intent (all rows), workflow family on rows
both raters call actionable (an id inside the other rater's also_acceptable
list counts as agreement), execution_allowed and unsupported, with N for each
and the list of disagreements for adjudication.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import os
from pathlib import Path

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("PYCSAMT_REPO", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(HERE))
ACTIONABLE = {"workflow", "code", "plot"}


def kappa(a: list, b: list) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return None if pe == 1 else (po - pe) / (1 - pe)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--second", required=True)
    ap.add_argument("--rater", required=True)
    ap.add_argument("--root", default=str(HERE))
    a = ap.parse_args()
    from pycsamt.agents._workflows import workflow_family

    fz = Path(a.root) / "frozen"
    out = fz / "labels_second.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists: second labels are never overwritten")
    first = {json.loads(l)["id"]: json.loads(l) for l in (fz / "labels_author.jsonl").read_text(encoding="utf-8").splitlines()}
    from e2_common import read_requests
    second = {}
    for d in read_requests(a.second)[0]:
        if d.get("task_id") in first:
            second[d["task_id"]] = {
                "id": d["task_id"], "rater": a.rater, "expected_intent": d.get("intent"),
                "expected_workflow": d.get("workflow") if d.get("intent") in ACTIONABLE else None,
                "also_acceptable": [w.strip() for w in str(d.get("also_acceptable") or "").split(",") if w.strip()],
                "execution_allowed": d.get("execution_allowed") == "yes",
                "unsupported": d.get("unsupported") == "yes", "rationale": d.get("rationale")}
    missing = sorted(set(first) - set(second))
    if missing:
        raise SystemExit(f"second rater left {len(missing)} rows unlabelled: {missing[:10]}")
    out.write_text("\n".join(json.dumps(second[k]) for k in first), encoding="utf-8")

    ids = list(first)
    res, disagree = {}, []
    ia = [first[i]["expected_intent"] for i in ids]
    ib = [second[i]["expected_intent"] for i in ids]
    res["intent"] = {"n": len(ids), "agreement": sum(x == y for x, y in zip(ia, ib)) / len(ids), "kappa": kappa(ia, ib)}

    act = [i for i in ids if first[i]["expected_intent"] in ACTIONABLE and second[i]["expected_intent"] in ACTIONABLE]
    def fam_agree(i):
        f, s = first[i], second[i]
        ok_f = {workflow_family(w) for w in [f["expected_workflow"], *f["also_acceptable"]] if w}
        ok_s = {workflow_family(w) for w in [s["expected_workflow"], *s["also_acceptable"]] if w}
        return workflow_family(s["expected_workflow"]) in ok_f or workflow_family(f["expected_workflow"]) in ok_s
    fa = [workflow_family(first[i]["expected_workflow"]) for i in act]
    fb = [workflow_family(first[i]["expected_workflow"]) if fam_agree(i) else workflow_family(second[i]["expected_workflow"]) for i in act]
    res["workflow_family_actionable"] = {"n": len(act), "agreement": (sum(map(fam_agree, act)) / len(act)) if act else None,
                                         "kappa": kappa(fa, fb)}
    for key in ("execution_allowed", "unsupported"):
        x = [first[i][key] for i in ids]; y = [second[i][key] for i in ids]
        res[key] = {"n": len(ids), "agreement": sum(p == q for p, q in zip(x, y)) / len(ids), "kappa": kappa(x, y)}
    for i in ids:
        why = [k for k, bad in (("intent", first[i]["expected_intent"] != second[i]["expected_intent"]),
                                ("workflow", i in act and not fam_agree(i)),
                                ("execution_allowed", first[i]["execution_allowed"] != second[i]["execution_allowed"]),
                                ("unsupported", first[i]["unsupported"] != second[i]["unsupported"])) if bad]
        if why:
            disagree.append({"id": i, "fields": why, "A": first[i], "B": second[i], "adjudication": None})
    res["n_disagreements"] = len(disagree)
    (Path(a.root) / "agreement.json").write_text(json.dumps({"summary": res, "disagreements": disagree}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
