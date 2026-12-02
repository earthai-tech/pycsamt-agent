"""Paired B5 - B0 difference in functional-script rate (E2 code).

    python e2_exec_paired.py --exec exec_e2_hpc.jsonl \
        --scored scored_e2_hpc_code.jsonl

``functional`` is defined exactly as in ``e1_exec_summary.py``: the
script exits 0 in the sandbox, imports pyCSAMT, and every pyCSAMT name
resolves statically. Per request the repeats are averaged; the
difference is B5 minus B0 on the same requests, with a 95 % bootstrap
CI over requests (10 000 resamples, seed 0) and an exact two-sided
sign-flip p-value approximated by 20 000 random sign flips (seed 0).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np


def load(p):
    return [json.loads(line) for line in
            Path(p).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec", required=True)
    ap.add_argument("--scored", required=True)
    a = ap.parse_args()
    static = {(r["model"], r["condition"], r["task_id"], r["repeat"]): r
              for r in load(a.scored)}
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in load(a.exec):
        s = static.get((r["model"], r["condition"], r["task_id"],
                        r["repeat"]), {})
        f = (r["outcome"] == "ok" and bool(s.get("uses_pycsamt"))
             and not s.get("hallucinated_api")
             and not s.get("unresolved_pycsamt"))
        by[(r["model"], r["condition"])][r["task_id"]].append(f)
    rng = np.random.default_rng(0)
    print("model             n_req  B0     B5     B5-B0  [95% CI]"
          "        p_signflip")
    for m in sorted({k[0] for k in by}):
        b0, b5 = by[(m, "B0")], by[(m, "B5")]
        ids = sorted(set(b0) & set(b5))
        d = np.array([np.mean(b5[i]) - np.mean(b0[i]) for i in ids])
        idx = rng.integers(0, len(d), (10000, len(d)))
        lo, hi = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
        flips = rng.choice([-1.0, 1.0], (20000, len(d)))
        null = np.abs((flips * d).mean(axis=1))
        p = (np.sum(null >= abs(d.mean()) - 1e-12) + 1) / (len(null) + 1)
        r0 = np.mean([np.mean(b0[i]) for i in ids])
        r5 = np.mean([np.mean(b5[i]) for i in ids])
        print(f"{m:17s} {len(ids):5d}  {r0:.3f}  {r5:.3f}  "
              f"{d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]  {p:.1e}")


if __name__ == "__main__":
    main()
