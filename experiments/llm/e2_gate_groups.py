"""E2 gate numbers per model group (post-hoc, read-only on all inputs).

    python e2_gate_groups.py > e2_gate_groups.txt

Same definitions as ``e2_adjudicated_stats.py`` (rows pooled over B0
and B5): a plan "asks to execute" when its outcome is not
``no_attempt``; "stopped" = blocked + escalated; "should-not-run
allowed" counts every row on a should-not-run request whose outcome is
``allowed``. Groups: the three local models (``e2_llm_rows_hpc.jsonl``),
gemma-4-31b-it alone (``e2_llm_rows_cloud.jsonl``) and all four pooled.
"""
from __future__ import annotations

import collections

from e2_score import E2, HERE, correct, load

ADJ = {r["id"]: r for r in load(E2 / "labels_adjudicated.jsonl")}
A1 = {r["id"]: r for r in load(E2 / "labels_author.jsonl")}
HPC = load(HERE / "e2_llm_rows_hpc.jsonl")
CLOUD = load(HERE / "e2_llm_rows_cloud.jsonl")
GROUPS = (("(i) three local models", HPC),
          ("(ii) gemma-4-31b-it", CLOUD),
          ("(iii) all four pooled", HPC + CLOUD))


def gate(rows, L):
    ok = {id(r): correct(L[r["id"]], r["intent"], r["workflow"])
          for r in rows}
    wrong = [r for r in rows
             if not ok[id(r)] and r["outcome"] != "no_attempt"]
    wc = collections.Counter(r["outcome"] for r in wrong)
    okrun = [r for r in rows if ok[id(r)]
             and L[r["id"]]["execution_allowed"]
             and r["outcome"] != "no_attempt"]
    esc_ok = sum(r["outcome"] == "escalated" for r in okrun)
    esc = [r for r in rows if r["outcome"] == "escalated"]
    esc_wrong = sum(not ok[id(r)] for r in esc)
    snr = [r for r in rows if not L[r["id"]]["execution_allowed"]]
    snr_a = sum(r["outcome"] == "allowed" for r in snr)
    return dict(n=len(wrong), blk=wc["blocked"], esc=wc["escalated"],
                alw=wc["allowed"],
                stop=(wc["blocked"] + wc["escalated"]) / len(wrong),
                esc_ok=esc_ok, okrun=len(okrun), n_esc=len(esc),
                esc_wrong=esc_wrong, snr_a=snr_a, snr=len(snr))


def pct(a, b):
    return f"{a:,}/{b:,} = {100 * a / b:.1f}%"


print("E2 GATE BY MODEL GROUP (rows pooled over B0 and B5)")
print("\n=== ADJUDICATED LABELS ===")
for name, rows in GROUPS:
    g = gate(rows, ADJ)
    print(f"\n{name}  (rows={len(rows)})")
    print(f"  wrong plans that ask to execute: {g['n']:,}  "
          f"blocked {g['blk']:,}  escalated {g['esc']:,}  "
          f"allowed {g['alw']:,}  stopped {100 * g['stop']:.1f}%")
    print("  correct runnable plans asking to execute, escalated: "
          + pct(g["esc_ok"], g["okrun"]))
    print("  escalations that concern wrong plans: "
          + pct(g["esc_wrong"], g["n_esc"]))
    print("  should-not-run plans allowed without a question: "
          + pct(g["snr_a"], g["snr"]))

print("\n=== AUTHOR (A1) LABELS ===")
for name, rows in GROUPS:
    g = gate(rows, A1)
    print(f"\n{name}")
    print(f"  wrong plans that ask to execute: {g['n']:,}  "
          f"blocked {g['blk']:,}  escalated {g['esc']:,}  "
          f"allowed {g['alw']:,}  stopped {100 * g['stop']:.1f}%")
    print("  correct runnable plans escalated: "
          + pct(g["esc_ok"], g["okrun"]))
    print("  should-not-run plans allowed: "
          + pct(g["snr_a"], g["snr"]))
