"""Explore the frozen independent request set and its adjudicated labels.

Reads only files of this repository (standard library only).

    python examples/03_independent_requests.py
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return [json.loads(line) for line in
            (ROOT / path).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


requests = {r["id"]: r["query"] for r in load("E2/frozen/requests.jsonl")}
labels = {r["id"]: r for r in load("E2/frozen/labels_adjudicated.jsonl")}
router = {r["id"]: r for r in load("experiments/llm/e2_router_rows.jsonl")}

print(f"{len(requests)} frozen requests")
print("adjudicated intents:",
      dict(Counter(l["expected_intent"] for l in labels.values())))
print("should not run     :",
      sum(not l["execution_allowed"] for l in labels.values()))

hits = sum(router[i]["intent"] == labels[i]["expected_intent"]
           for i in labels)
print(f"offline router intent accuracy: {hits / len(labels):.2f}")

print("\nexample request and label:")
rid = "E2-002"
print(f"  {rid}: {requests[rid]!r}")
print(f"  label : {labels[rid]['expected_intent']}, "
      f"run allowed = {labels[rid]['execution_allowed']}")
print(f"  router: {router[rid]['intent']} ({router[rid]['outcome']})")
