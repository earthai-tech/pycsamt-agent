"""Summarise the sandbox execution of E1 code (exec_*.jsonl from e1_execute.py).

    python e1_exec_summary.py --exec exec_hpc.jsonl

Reports per model x condition: share of scripts that use pyCSAMT, share that
run to completion (exit 0), share that use pyCSAMT AND run (the outcome that
matters), with task-level bootstrap 95 % CIs, and the error-type mix of the
pyCSAMT scripts that fail.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
API_ERRORS = {"ImportError", "ModuleNotFoundError", "AttributeError"}


def ci(rows, pred, n_boot=2000, seed=1):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["task_id"]].append(bool(pred(r)))
    ids, rng = list(by), random.Random(seed)
    f = lambda s: sum(sum(by[i]) for i in s) / max(1, sum(len(by[i]) for i in s))
    bs = sorted(f([rng.choice(ids) for _ in ids]) for _ in range(n_boot))
    return f(ids), bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec", default=str(HERE / "exec_hpc.jsonl"))
    ap.add_argument("--scored", default=str(HERE / "scored_hpc.jsonl"),
                    help="static scores (e1_harness score): AST-resolved pyCSAMT calls")
    a = ap.parse_args()
    rows = [json.loads(l) for l in Path(a.exec).read_text(encoding="utf-8").splitlines() if l.strip()]
    static = {}
    for l in Path(a.scored).read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        if r.get("kind") == "code":
            static[(r["model"], r["condition"], r["task_id"], r["repeat"])] = r
    for r in rows:
        s = static.get((r["model"], r["condition"], r["task_id"], r["repeat"]), {})
        # functional = runs AND really calls pyCSAMT AND every pyCSAMT symbol resolves
        r["functional"] = (r["outcome"] == "ok" and bool(s.get("uses_pycsamt"))
                           and not s.get("hallucinated_api") and not s.get("unresolved_pycsamt"))
        r["uses_pycsamt"] = bool(s.get("uses_pycsamt"))
    print(f"{len(rows)} executed scripts")
    print("model             cond  n    uses_pycsamt  runs(any)  functional [95% CI]    failing pycsamt: API / signature / other")
    for m in sorted({r["model"] for r in rows}):
        for c in ("B0", "B1", "B5"):
            g = [r for r in rows if r["model"] == m and r["condition"] == c]
            if not g:
                continue
            k, lo, hi = ci(g, lambda r: r["functional"])
            fail = [r for r in g if r["uses_pycsamt"] and r["outcome"] != "ok"]
            api = sum(r["outcome"] in API_ERRORS for r in fail)
            sig = sum(r["outcome"] == "TypeError" for r in fail)
            print(f"{m:17s} {c}  {len(g):4d}  {sum(r['uses_pycsamt'] for r in g) / len(g):10.2f}"
                  f"  {sum(r['outcome'] == 'ok' for r in g) / len(g):9.2f}  {k:6.2f} [{lo:.2f},{hi:.2f}]"
                  f"      {api} / {sig} / {len(fail) - api - sig}")
    print("\noutcome mix (pyCSAMT scripts):",
          collections.Counter(r["outcome"] for r in rows if r["uses_pycsamt"]).most_common(10))


if __name__ == "__main__":
    main()
