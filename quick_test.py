"""Quick test for the pyCSAMT-Agent evaluation (offline, about one minute).

Run from the repository root::

    python quick_test.py

The test does not call a language model and needs no network, API key or
field data. It checks three things:

1. Integrity: every archived record in this repository is byte-identical
   to the Zenodo record 10.5281/zenodo.24577789 (``MANIFEST_sha256.txt``).
2. Re-scoring: the analysis scripts in ``experiments/llm`` are run on the
   stored records, and their output is compared with the stored output
   behind Tables 2 and 4 of the paper (blank lines
   and a byte-order mark are ignored).
3. Routing with pyCSAMT (2.6.5 or newer): the deterministic offline router of the
   installed package classifies the 120 frozen independent requests, and
   the intent and workflow of every request are compared with the
   archived router rows (``experiments/llm/e2_router_rows.jsonl``).

The exit status is 0 when every check passes and 1 otherwise.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LLM = ROOT / "experiments" / "llm"
E2 = ROOT / "E2" / "frozen"

# (script, arguments, stored output it must reproduce, paper item)
RESCORE = [
    ("e1_paired.py", [], "paired_summary.txt", "Table 2 (paired tests)"),
    ("e1_exec_summary.py", [], "exec_summary_hpc.txt",
     "Table 2 (functional scripts)"),
    ("e2_adjudicated_stats.py", [], "e2_adjudicated_stats.txt",
     "Table 4 (three local models)"),
    ("e2_adjudicated_stats_cloud.py", [],
     "e2_adjudicated_stats_cloud.txt", "Table 4 (gemma-4-31b-it)"),
    ("e2_gate_groups.py", [], "e2_gate_groups.txt",
     "gate on the independent requests"),
]
ACTIONABLE = {"workflow", "code", "plot"}


def _lines(text: str) -> list[str]:
    """Normalise script output: no BOM, no blank lines, no trailing space."""
    text = text.lstrip("﻿")
    return [l.rstrip() for l in text.splitlines() if l.strip()]


def check_integrity() -> bool:
    bad, n = [], 0
    for line in (ROOT / "MANIFEST_sha256.txt").read_text(
            encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, rel = line.split("  ", 1)
        n += 1
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if got != digest:
            bad.append(rel)
    print(f"[1] integrity: {n - len(bad)}/{n} files identical to the "
          f"Zenodo record")
    for rel in bad:
        print(f"    MISMATCH {rel}")
    return not bad


def _archived_files(folder: Path) -> dict[Path, bytes]:
    """Bytes of the manifest files under ``folder``.

    Some analysis scripts rewrite a stored summary as a side effect (for
    example ``e1_paired.py`` writes ``paired_summary.json``, with the line
    endings of the current platform). The archived bytes are restored after
    re-scoring so that the integrity check still passes on the next run.
    """
    files = {}
    for line in (ROOT / "MANIFEST_sha256.txt").read_text(
            encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        path = ROOT / line.split("  ", 1)[1]
        if folder in path.parents:
            files[path] = path.read_bytes()
    return files


def check_rescore() -> bool:
    ok = True
    print("[2] re-scoring the stored records")
    archived = _archived_files(LLM)
    try:
        ok = _rescore()
    finally:
        for path, data in archived.items():
            if path.read_bytes() != data:
                path.write_bytes(data)
    return ok


def _rescore() -> bool:
    ok = True
    for script, args, stored, item in RESCORE:
        t0 = time.time()
        res = subprocess.run(
            [sys.executable, script, *args], cwd=LLM,
            capture_output=True, text=True, encoding="utf-8")
        same = (res.returncode == 0 and _lines(res.stdout)
                == _lines((LLM / stored).read_text(encoding="utf-8-sig")))
        ok &= same
        print(f"    {'PASS' if same else 'FAIL'}  {script:32s} "
              f"-> {stored:32s} {time.time() - t0:5.1f} s  [{item}]")
        if res.returncode != 0:
            print("    " + res.stderr.strip().replace("\n", "\n    "))
    return ok


def check_router() -> bool:
    from pycsamt.agents._workflows import (classify_workflow,
                                           normalise_workflow)
    from pycsamt.agents.router import classify_intent_offline

    def load(p):
        return [json.loads(l) for l in
                Path(p).read_text(encoding="utf-8-sig").splitlines()
                if l.strip()]

    archived = {r["id"]: r for r in load(LLM / "e2_router_rows.jsonl")}
    diff = []
    for req in load(E2 / "requests.jsonl"):
        text = req["query"]
        intent = classify_intent_offline(text)[0]
        wf = classify_workflow(text) if intent in ACTIONABLE else None
        wf = normalise_workflow(wf) if wf else None
        ref = archived[req["id"]]
        if (intent, wf) != (ref["intent"], ref["workflow"]):
            diff.append((req["id"], (intent, wf),
                         (ref["intent"], ref["workflow"])))
    n = len(archived)
    print(f"[3] offline router (pyCSAMT): {n - len(diff)}/{n} requests "
          f"give the archived intent and workflow")
    for d in diff:
        print(f"    DIFF {d[0]}: now {d[1]}, archived {d[2]}")
    return not diff


def main() -> int:
    t0 = time.time()
    try:
        import pycsamt
    except ImportError:
        print("pyCSAMT is not installed: pip install 'pycsamt>=2.6.5'")
        return 1
    where = Path(pycsamt.__file__).parent
    print(f"pyCSAMT {pycsamt.__version__} from {where}")
    print(f"Python {sys.version.split()[0]}")
    release = tuple(int(x) for x in
                    re.findall(r"\d+", pycsamt.__version__)[:3])
    if release < (2, 6, 5):
        print("pyCSAMT 2.6.5 or newer is needed: "
              "pip install 'pycsamt>=2.6.5'")
        return 1
    if not re.match(r"2\.6\.5$", pycsamt.__version__):
        print("note: the archived records were produced with pyCSAMT "
              "2.6.5; a newer version may route some requests "
              "differently")
    results = [check_integrity(), check_rescore(), check_router()]
    passed = all(results)
    print(f"\n{'ALL CHECKS PASSED' if passed else 'SOME CHECKS FAILED'}"
          f" in {time.time() - t0:.0f} s")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
