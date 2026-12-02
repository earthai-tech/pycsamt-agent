"""Paired within-model comparisons of E1 conditions (B5 vs B0, B5 vs B1).

    python e1_paired.py > paired_summary.txt

For each model and outcome (plan correct, functional script) the unit of
analysis is the request: per-request rates are averaged over the five
repetitions, so repetitions of one request are never treated as
independent. Reported per comparison:

* mean paired difference d = mean_i (p_i^B5 - p_i^Bx) with a 95 %
  bootstrap interval over requests (5,000 resamples);
* exact two-sided sign-flip permutation p-value on the per-request
  differences (all 2^n sign patterns when n <= 20 non-zero differences,
  otherwise 200,000 random patterns);
* exact McNemar test on the per-request majority outcome (>= 3 of 5);
* Holm-adjusted p-values over all comparisons of the same outcome.

Writes paired_summary.json next to this script.
"""
from __future__ import annotations

import collections
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(20261111)


def load(name):
    p = HERE / name
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()
            if l.strip()]


def per_request(rows, key):
    """{(model, cond): {task: mean outcome}}."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        acc[(r["model"], r["condition"])][r["task_id"]].append(bool(r[key]))
    return {k: {t: float(np.mean(v)) for t, v in d.items()}
            for k, d in acc.items()}


def signflip_p(d):
    d = np.asarray([x for x in d if x != 0.0])
    n = d.size
    if n == 0:
        return 1.0
    obs = abs(d.sum())
    if n <= 20:
        tot = 0
        hits = 0
        for signs in itertools.product((1, -1), repeat=n):
            tot += 1
            hits += abs((d * signs).sum()) >= obs - 1e-12
        return hits / tot
    s = RNG.choice((1, -1), size=(200_000, n))
    return float((np.abs((s * d).sum(1)) >= obs - 1e-12).mean())


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def compare(table, model, a, b):
    ta, tb = table.get((model, a)), table.get((model, b))
    ids = sorted(set(ta) & set(tb))
    d = np.array([ta[i] - tb[i] for i in ids])
    boot = [d[RNG.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    ma = np.array([ta[i] >= 0.5 for i in ids])  # majority >= 3 of 5
    mb = np.array([tb[i] >= 0.5 for i in ids])
    b_ = int((ma & ~mb).sum())
    c_ = int((~ma & mb).sum())
    return {"model": model, "comparison": f"{a} vs {b}", "n_requests": len(ids),
            "rate_a": float(np.mean([ta[i] for i in ids])),
            "rate_b": float(np.mean([tb[i] for i in ids])),
            "diff": float(d.mean()),
            "ci95": [float(np.percentile(boot, 2.5)),
                     float(np.percentile(boot, 97.5))],
            "p_signflip": signflip_p(d),
            "mcnemar_a_only": b_, "mcnemar_b_only": c_,
            "p_mcnemar": mcnemar_exact(b_, c_)}


def main() -> None:
    plans = [r for r in load("plan_gate_hpc.jsonl") + load("plan_gate_cloud.jsonl")
             if r.get("labelled") and r["model"] != "gemini-3.5-flash"]
    static = {}
    for r in load("scored_hpc.jsonl") + load("scored_cloud.jsonl"):
        if r.get("kind") == "code":
            static[(r["model"], r["condition"], r["task_id"], r["repeat"])] = r
    code = [r for r in load("exec_hpc.jsonl") + load("exec_cloud.jsonl")
            if r["model"] != "gemini-3.5-flash"]  # free tier, not reported
    for r in code:
        s = static.get((r["model"], r["condition"], r["task_id"], r["repeat"]), {})
        r["functional"] = (r["outcome"] == "ok" and bool(s.get("uses_pycsamt"))
                           and not s.get("hallucinated_api")
                           and not s.get("unresolved_pycsamt"))
    out = {}
    for name, rows, key in (("plan_correct", plans, "correct"),
                            ("functional", code, "functional")):
        table = per_request(rows, key)
        models = sorted({m for m, _ in table})
        res = [compare(table, m, "B5", x) for m in models for x in ("B0", "B1")]
        for r, a in zip(res, holm([r["p_signflip"] for r in res])):
            r["p_signflip_holm"] = float(a)
        out[name] = res
        print(f"\n{name}")
        print("model             comp       n   rate_B5 rate_Bx   diff  [95% CI]"
              "        p_flip  p_holm  McNemar(B5only/Bxonly,p)")
        for r in res:
            print(f"{r['model']:17s} {r['comparison']:9s} {r['n_requests']:3d}"
                  f"  {r['rate_a']:.2f}    {r['rate_b']:.2f}  {r['diff']:+.2f}"
                  f"  [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}]"
                  f"  {r['p_signflip']:.4f}  {r['p_signflip_holm']:.4f}"
                  f"  {r['mcnemar_a_only']}/{r['mcnemar_b_only']}, "
                  f"{r['p_mcnemar']:.4f}")
    (HERE / "paired_summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
