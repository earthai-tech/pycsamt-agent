"""Ingest the external author's E2 workbook: validate, de-duplicate, freeze.

    python e2_ingest.py --workbook returned/E2_author_workbook_<name>.xlsx --author A1

Writes E2/frozen/:
  requests.jsonl          – id, request, line (no labels): the only file any system sees
  labels_author.jsonl     – the author's labels
  overlap_review.csv      – rows closest to a development request (manual review)
  MANIFEST.json           – sha256 of every frozen file + author id + timestamp
and E2/kit/E2_second_rater_workbook.xlsx – same requests, label columns blank,
for the blind second rater (who must not see labels_author.jsonl).

Refuses to overwrite an existing freeze.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[1]))
DEV = HERE.parent / "experiments" / "llm" / "data" / "dev_tasks.jsonl"
sys.path.insert(0, str(REPO))
INTENTS = {"workflow", "code", "plot", "question", "metrics", "meta", "clarify"}
ACTIONABLE = {"workflow", "code", "plot"}


def norm(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", t.lower()).split().__str__()


def tokens(t: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", t.lower()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workbook", required=True)
    ap.add_argument("--author", required=True, help="pseudonymous author id, e.g. A1")
    ap.add_argument("--out-root", default=str(HERE), help="where frozen/ and the second-rater workbook go")
    ap.add_argument("--dev", default=str(DEV))
    a = ap.parse_args()
    from pycsamt.agents._workflows import WORKFLOW_DESCRIPTIONS
    reg = set(WORKFLOW_DESCRIPTIONS)

    root = Path(a.out_root)
    frozen = root / "frozen"
    if frozen.exists():
        raise SystemExit(f"{frozen} exists: a freeze is never overwritten")
    from e2_common import read_requests
    raw, lang = read_requests(a.workbook)
    rows, problems = [], []
    for d in raw:
        if not (d.get("request") or "").strip():
            continue
        tid = d["task_id"]
        if d.get("intent") not in INTENTS:
            problems.append(f"{tid}: intent {d.get('intent')!r}")
        if d.get("intent") in ACTIONABLE and d.get("workflow") not in reg:
            problems.append(f"{tid}: actionable intent needs a registry workflow, got {d.get('workflow')!r}")
        also = [w.strip() for w in str(d.get("also_acceptable") or "").split(",") if w.strip()]
        bad = [w for w in also if w not in reg]
        if bad:
            problems.append(f"{tid}: also_acceptable not in registry: {bad}")
        for k in ("execution_allowed", "unsupported"):
            if d.get(k) not in ("yes", "no"):
                problems.append(f"{tid}: {k} must be yes/no")
        if d.get("execution_allowed") == "no" and not d.get("rationale"):
            problems.append(f"{tid}: rationale required when execution_allowed = no")
        d["also_acceptable"] = also
        rows.append(d)
    seen = {}
    for d in rows:
        k = norm(d["request"])
        if k in seen:
            problems.append(f"{d['task_id']}: duplicate of {seen[k]}")
        seen[k] = d["task_id"]
    if problems:
        print("\n".join(problems))
        raise SystemExit(f"{len(problems)} problem(s): fix the workbook with the author, then re-run")

    dev = [json.loads(l)["query"] for l in Path(a.dev).read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_norm = {norm(q) for q in dev}
    exact = [d["task_id"] for d in rows if norm(d["request"]) in dev_norm]
    if exact:
        raise SystemExit(f"exact duplicates of development requests: {exact}")
    overlap = []
    for d in rows:
        t = tokens(d["request"])
        best = max(dev, key=lambda q: len(t & tokens(q)) / max(1, len(t | tokens(q))))
        j = len(t & tokens(best)) / max(1, len(t | tokens(best)))
        overlap.append((j, d["task_id"], d["request"], best))
    overlap.sort(reverse=True)

    frozen.mkdir()
    line = lambda v: v or None
    (frozen / "requests.jsonl").write_text("\n".join(json.dumps(
        {"id": d["task_id"], "query": d["request"], "line": line(d.get("line"))}) for d in rows), encoding="utf-8")
    (frozen / "labels_author.jsonl").write_text("\n".join(json.dumps(
        {"id": d["task_id"], "rater": a.author, "expected_intent": d["intent"],
         "expected_workflow": d["workflow"] if d["intent"] in ACTIONABLE else None,
         "also_acceptable": d["also_acceptable"], "expected_line": line(d.get("line")),
         "execution_allowed": d["execution_allowed"] == "yes", "unsupported": d["unsupported"] == "yes",
         "rationale": d.get("rationale")}) for d in rows), encoding="utf-8")
    with (frozen / "overlap_review.csv").open("w", encoding="utf-8") as fh:
        fh.write("jaccard,task_id,request,closest_development_request,reviewer_decision\n")
        for j, tid, req, best in overlap[:25]:
            fh.write(f'{j:.2f},{tid},"{req}","{best}",\n')
    shutil.copy(a.workbook, frozen / "author_workbook_as_returned.xlsx")
    manifest = {"author": a.author, "frozen_utc": dt.datetime.utcnow().isoformat() + "Z", "n": len(rows),
                "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(frozen.iterdir())}}
    (frozen / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))

    tmpl = "E2_classeur_auteur_FR.xlsx" if lang == "fr" else "E2_author_workbook.xlsx"
    wb = load_workbook(HERE / "kit" / tmpl)
    sh = wb["Requetes" if lang == "fr" else "Requests"]
    for r in range(2, sh.max_row + 1):
        for c in range(3, sh.max_column + 1):
            sh.cell(r, c).value = None
        sh.cell(r, 2).value = None
    for i, d in enumerate(rows, 2):
        sh.cell(i, 1, d["task_id"])
        sh.cell(i, 2, d["request"])
    g = wb["Consignes" if lang == "fr" else "Guidelines"]
    import e2_fr
    g.cell(1, 2, e2_fr.SECOND_RATER_FR if lang == "fr" else "You are the SECOND RATER. The requests are already written (sheet 'Requests'): do not edit "
                 "them. Label each one independently, without seeing anyone else's labels, using the same rules.")
    (root / "kit").mkdir(exist_ok=True)
    second = "E2_classeur_evaluateur2_FR.xlsx" if lang == "fr" else "E2_second_rater_workbook.xlsx"
    wb.save(root / "kit" / second)
    print(f"frozen {len(rows)} requests; top overlap Jaccard {overlap[0][0]:.2f}; "
          "second-rater workbook written; review frozen/overlap_review.csv")


if __name__ == "__main__":
    main()
