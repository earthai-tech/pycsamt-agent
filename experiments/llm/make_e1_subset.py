"""Draw the stratified E1 task subset used for the local-model runs.

The full dev set (240 tasks x 3 conditions x 2 kinds x 5 repeats = 7,200
calls per model) needs 8-12 days per model on the CPU-only laptop, so E1 is
run on a fixed, stratified 40-task subset with the full 5 repeats. Strata are
the benchmark categories (allocation below, at least 2 per category);
``workflow_direct`` tasks are additionally spread over their expected
workflows. The draw is seeded and the output is committed with the runs.

    python make_e1_subset.py  ->  data/e1_subset_tasks.jsonl, data/e1_subset.json
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261105
ALLOC = {"workflow_direct": 11, "code_generation": 8, "question": 5,
         "retrieval_paraphrase": 4, "clarify": 3, "plot": 3, "meta": 2,
         "metrics": 2, "question_general": 2}


def main() -> None:
    tasks = {json.loads(l)["id"]: json.loads(l)
             for l in (HERE / "data/dev_tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    labels = [json.loads(l) for l in (HERE / "data/dev_labels.jsonl").read_text(encoding="utf-8").splitlines()
              if l.strip()]
    rng = random.Random(SEED)
    by_cat = defaultdict(list)
    for lab in labels:
        by_cat[lab["category"]].append(lab)
    chosen = []
    for cat, n in ALLOC.items():
        pool = sorted(by_cat[cat], key=lambda x: x["id"])
        if cat == "workflow_direct":
            by_wf = defaultdict(list)
            for lab in pool:
                by_wf[str(lab["expected_workflow"])].append(lab)
            wfs = sorted(by_wf)
            for lst in by_wf.values():
                rng.shuffle(lst)
            picked, i = [], 0
            while len(picked) < n:  # round-robin over workflows
                lst = by_wf[wfs[i % len(wfs)]]
                if lst:
                    picked.append(lst.pop())
                i += 1
        else:
            picked = rng.sample(pool, n)
        chosen += picked
    assert len(chosen) == sum(ALLOC.values()) == 40
    ids = [c["id"] for c in chosen]
    with (HERE / "data/e1_subset_tasks.jsonl").open("w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps(tasks[i]) + "\n")
    (HERE / "data/e1_subset.json").write_text(json.dumps(
        {"seed": SEED, "allocation": ALLOC, "n": len(ids), "ids": ids,
         "categories": {c["id"]: c["category"] for c in chosen},
         "workflows": {c["id"]: c["expected_workflow"] for c in chosen}}, indent=2))
    print(len(ids), "tasks")


if __name__ == "__main__":
    main()
