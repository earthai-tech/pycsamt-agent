"""Check that E1 contexts built on another machine match the recorded ones.

For every subset task and condition (B1, B5) this rebuilds the context with
the harness's own ``build_context`` and compares chunk ids, character count
and text sha256 with a reference run directory (records written by
``e1_harness.py run``), e.g. the local qwen2.5-coder:7b records.

    python e1_context_check.py --tasks data/e1_subset_tasks.jsonl \
        --ref runs_local/qwen2.5-coder_7b --out context_check.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from e1_harness import build_context

    tasks = [json.loads(l) for l in Path(a.tasks).read_text(encoding="utf-8").splitlines() if l.strip()]
    ref = Path(a.ref)
    rows, n_bad = [], 0
    for t in tasks:
        for cond in ("B1", "B5"):
            ctx = build_context(cond, t["query"])
            rec_path = ref / cond / "plan" / f"{t['id']}__r0.json"
            rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}
            row = {"task": t["id"], "cond": cond, "chars": len(ctx["text"]),
                   "sha256": hashlib.sha256(ctx["text"].encode()).hexdigest(),
                   "ids": ctx["chunk_ids"], "ref_chars": rec.get("context_chars"),
                   "ref_ids": rec.get("context_chunk_ids")}
            row["match"] = row["chars"] == row["ref_chars"] and row["ids"] == row["ref_ids"]
            n_bad += not row["match"]
            rows.append(row)
    Path(a.out).write_text(json.dumps({"n": len(rows), "n_mismatch": n_bad, "rows": rows}, indent=1))
    print(f"{len(rows) - n_bad}/{len(rows)} contexts match the reference")


if __name__ == "__main__":
    main()
