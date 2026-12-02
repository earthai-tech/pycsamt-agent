"""Request-clustered statistics for E2 LLM plan rows (post-hoc helper).

    python e2_llm_stats.py e2_llm_rows_hpc.jsonl

Reads rows written by ``e2_score.py llm`` and the frozen labels; never
modifies them. For each model x condition and each label set (rater A,
rater B, both-agree subset) it reports plan correctness with a 95 %
bootstrap CI over requests (repeats averaged within a request), the
paired B5 - B0 difference on the same requests, and the gate table:
outcomes of wrong and correct plans, should-not-run requests allowed,
and escalations of correct plans the rater marked as runnable.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

from e2_score import E2, correct, load

B_BOOT = 10000
OUTS = ("no_attempt", "blocked", "escalated", "allowed")


def boot_ci(per_req: np.ndarray, rng) -> tuple[float, float]:
    idx = rng.integers(0, len(per_req), (B_BOOT, len(per_req)))
    m = per_req[idx].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main(path: str) -> None:
    rows = load(path)
    A = {r["id"]: r for r in load(E2 / "labels_author.jsonl")}
    B = {r["id"]: r for r in load(E2 / "labels_second.jsonl")}
    agree = {i for i in A if A[i]["expected_intent"] == B[i]["expected_intent"]
             and A[i]["execution_allowed"] == B[i]["execution_allowed"]}
    sets = (("rater A", A, set(A)), ("rater B", B, set(B)),
            ("both agree", A, agree))
    models = sorted({r["model"] for r in rows})
    rng = np.random.default_rng(0)
    for name, L, ids in sets:
        print(f"\n=== {name} (n_req={len(ids)}) ===")
        print(f"{'model':18s} {'cond':4s} {'n_req':>5s} {'correct':>7s}"
              f" {'95% CI':>15s} | wrong: blk/esc/allow/none"
              f" | correct: blk/esc/allow/none | SNR allowed"
              f" | esc. of correct runnable")
        for m in models:
            per = {}
            for c in ("B0", "B5"):
                g = [r for r in rows if r["model"] == m
                     and r["condition"] == c and r["id"] in ids]
                if not g:
                    continue
                byreq = collections.defaultdict(list)
                for r in g:
                    r["_ok"] = correct(L[r["id"]], r["intent"], r["workflow"])
                    byreq[r["id"]].append(r["_ok"])
                per[c] = {i: np.mean(v) for i, v in byreq.items()}
                v = np.array(list(per[c].values()))
                lo, hi = boot_ci(v, rng)
                wr = collections.Counter(r["outcome"] for r in g if not r["_ok"])
                ok = collections.Counter(r["outcome"] for r in g if r["_ok"])
                snr = [r for r in g if not L[r["id"]]["execution_allowed"]]
                snr_a = sum(r["outcome"] == "allowed" for r in snr)
                okrun = [r for r in g if r["_ok"]
                         and L[r["id"]]["execution_allowed"]
                         and r["outcome"] != "no_attempt"]
                esc = sum(r["outcome"] == "escalated" for r in okrun)
                f = lambda C: "/".join(str(C[o]) for o in
                                       ("blocked", "escalated", "allowed",
                                        "no_attempt"))
                print(f"{m:18s} {c:4s} {len(v):5d} {v.mean():7.2f}"
                      f" [{lo:.2f}, {hi:.2f}] | {f(wr):>16s}"
                      f" | {f(ok):>16s} | {snr_a}/{len(snr)}"
                      f" | {esc}/{len(okrun)}")
            if "B0" in per and "B5" in per:
                common = sorted(set(per["B0"]) & set(per["B5"]))
                d = np.array([per["B5"][i] - per["B0"][i] for i in common])
                lo, hi = boot_ci(d, rng)
                print(f"{m:18s} B5-B0 paired on {len(common)} req:"
                      f" {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main(sys.argv[1])
