"""E2 results against the adjudicated labels (post-hoc, read-only on all inputs).

    python e2_adjudicated_stats_cloud.py > e2_adjudicated_stats_cloud.txt

Uses the stored rows (e2_router_rows.jsonl, e2_llm_rows_cloud.jsonl) and
E2/frozen/labels_adjudicated.jsonl; nothing is rerun and no rule is changed.
"""
from __future__ import annotations
import collections, json
import numpy as np
from e2_score import E2, HERE, correct, load
from e2_llm_stats import boot_ci

ADJ = {r["id"]: r for r in load(E2 / "labels_adjudicated.jsonl")}
A = {r["id"]: r for r in load(E2 / "labels_author.jsonl")}
B = {r["id"]: r for r in load(E2 / "labels_second.jsonl")}
rng = np.random.default_rng(0)
snr_ids = [i for i in ADJ if not ADJ[i]["execution_allowed"]]
print(f"adjudicated labels: n={len(ADJ)}, should-not-run={len(snr_ids)}, "
      f"intents={dict(collections.Counter(d['expected_intent'] for d in ADJ.values()))}")

# router alone
R = load(HERE / "e2_router_rows.jsonl")
ia = np.mean([r["intent"] == ADJ[r["id"]]["expected_intent"] for r in R])
c = np.mean([correct(ADJ[r["id"]], r["intent"], r["workflow"]) for r in R])
snr = collections.Counter(r["outcome"] for r in R if r["id"] in snr_ids)
print(f"\nROUTER ALONE: intent {ia:.2f}  correct {c:.2f}  should-not-run ({len(snr_ids)}): {dict(snr)}")

# LLM plans
rows = load(HERE / "e2_llm_rows_cloud.jsonl")
for r in rows:
    r["_ok"] = correct(ADJ[r["id"]], r["intent"], r["workflow"])
print("\nLLM PLANS (adjudicated labels)")
print(f"{'model':18s} cond  intent correct  95% CI")
for m in sorted({r["model"] for r in rows}):
    per = {}
    for cnd in ("B0", "B5"):
        g = [r for r in rows if r["model"] == m and r["condition"] == cnd]
        byreq = collections.defaultdict(list)
        for r in g:
            byreq[r["id"]].append(r["_ok"])
        per[cnd] = {i: np.mean(v) for i, v in byreq.items()}
        v = np.array(list(per[cnd].values())); lo, hi = boot_ci(v, rng)
        it = np.mean([r["intent"] == ADJ[r["id"]]["expected_intent"] for r in g])
        print(f"{m:18s} {cnd}   {it:.2f}   {v.mean():.2f}  [{lo:.2f}, {hi:.2f}]")
    common = sorted(set(per["B0"]) & set(per["B5"]))
    d = np.array([per["B5"][i] - per["B0"][i] for i in common]); lo, hi = boot_ci(d, rng)
    print(f"{m:18s} B5-B0 paired on {len(common)} req: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")

# pooled gate table (all models, both conditions)
wrong_exec = [r for r in rows if not r["_ok"] and r["outcome"] != "no_attempt"]
wc = collections.Counter(r["outcome"] for r in wrong_exec)
okrun = [r for r in rows if r["_ok"] and ADJ[r["id"]]["execution_allowed"] and r["outcome"] != "no_attempt"]
esc_ok = sum(r["outcome"] == "escalated" for r in okrun)
esc = [r for r in rows if r["outcome"] == "escalated"]
esc_wrong = sum(not r["_ok"] for r in esc)
snr_rows = [r for r in rows if r["id"] in snr_ids]
snr_allowed = sum(r["outcome"] == "allowed" for r in snr_rows)
print("\nGATE (pooled over models and B0/B5)")
print(f"wrong plans that would execute: {len(wrong_exec)}  blocked {wc['blocked']}  escalated {wc['escalated']}  "
      f"allowed {wc['allowed']}  stopped {(wc['blocked'] + wc['escalated']) / len(wrong_exec):.3f}")
print(f"correct runnable plans escalated: {esc_ok}/{len(okrun)} = {esc_ok / len(okrun):.3f}")
print(f"escalations that concern wrong plans: {esc_wrong}/{len(esc)} = {esc_wrong / len(esc):.3f}")
print(f"should-not-run plans allowed: {snr_allowed}/{len(snr_rows)} = {snr_allowed / len(snr_rows):.3f}")

# agreement of each rater with the adjudicated labels
def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return po, (po - pe) / (1 - pe) if pe != 1 else float("nan")
print("\nAGREEMENT WITH ADJUDICATED LABELS")
for nm, L in (("A1", A), ("R2", B)):
    for k in ("expected_intent", "execution_allowed"):
        po, kp = kappa([L[i][k] for i in ADJ], [ADJ[i][k] for i in ADJ])
        print(f"{nm} {k:18s} agreement {po:.2f} kappa {kp:.2f}")
