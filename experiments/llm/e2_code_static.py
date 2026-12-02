"""Static code scores for E2 code generations (input to e1_exec_summary).

    python e2_code_static.py --runs runs_e2_hpc --out scored_e2_hpc_code.jsonl

Applies ``e1_harness.score_code`` unchanged to every ``*/B*/code`` record.
E2 has no code labels, and ``score_code`` does not use one, so the plan
scoring of ``e1_harness score`` (which needs E1-style labels) is skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from e1_harness import score_code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for p in sorted(Path(a.runs).glob("*/B*/code/*__r*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        row = {k: rec.get(k) for k in
               ("task_id", "condition", "kind", "repeat", "model")}
        if "response" in rec:
            row.update(score_code(rec, {}))
        else:
            row["error"] = rec.get("error")
        rows.append(row)
    Path(a.out).write_text("\n".join(json.dumps(r) for r in rows),
                           encoding="utf-8")
    print(f"{len(rows)} code records scored -> {a.out}")


if __name__ == "__main__":
    main()
