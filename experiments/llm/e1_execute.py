"""E1 code outcome (4): run every generated script in an isolated container.

Each script runs in the pyCSAMT fixture image (packaging/agent-fixture, built
from git-tracked files at the frozen commit) with no network, a read-only
root, the Baohuashan EDI lines mounted read-only at the path the prompt names
(data/AMT/WILLY_DATA/<LINE>/), a writable tmpfs work directory, 2 CPUs, 4 GB
and a wall-clock limit. Run from WSL2 (needs ``docker``):

    python3 e1_execute.py --runs runs_hpc --image pycsamt-agent-fixture:<rev> \
        --out exec_hpc.jsonl --workers 4

Outcome per script: ``ok`` (exit 0), ``timeout``, or the final exception type
(ImportError/ModuleNotFoundError/AttributeError = API that does not exist,
TypeError = wrong call signature, FileNotFoundError = wrong data path, ...).
Resumable: scripts already in --out are skipped.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import subprocess
import tempfile
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[2]))
EXC = re.compile(r"^(\w+(?:\.\w+)*(?:Error|Exception|Exit|Interrupt|Warning))\b", re.M)


def extract_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", re.S)
    return max(m, key=len) if m else (text or "")


def run_one(path: Path, image: str, data: Path, timeout: int) -> dict:
    rec = json.loads(path.read_text(encoding="utf-8"))
    row = {k: rec[k] for k in ("task_id", "model", "condition", "repeat")}
    code = extract_code((rec.get("response") or {}).get("text", ""))
    row["uses_pycsamt"] = bool(re.search(r"^\s*(from|import)\s+pycsamt\b", code, re.M | re.I))
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "script.py"
        script.write_text(code, encoding="utf-8")
        name = f"e1x-{abs(hash(str(path))) % 10**10}"
        cmd = ["docker", "run", "--rm", "--name", name, "--network", "none",
               "--read-only", "--tmpfs", "/tmp:size=512m", "--tmpfs", "/work:size=1g,uid=65534",
               "--memory", "4g", "--cpus", "2", "--pids-limit", "256",
               "-e", "MPLBACKEND=Agg", "-e", "HOME=/tmp",
               "-v", f"{data}:/work/data/AMT/WILLY_DATA:ro",
               "-v", f"{script}:/opt/script.py:ro",
               "-w", "/work", image, "python", "/opt/script.py"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            err = p.stderr or ""
            row["exit"] = p.returncode
            exc = EXC.findall(err.splitlines()[-1] if err.strip() else "") or EXC.findall(err)
            row["outcome"] = "ok" if p.returncode == 0 else (exc[-1].split(".")[-1] if exc else f"exit{p.returncode}")
            row["stderr_tail"] = err[-400:]
            row["stdout_chars"] = len(p.stdout or "")
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], capture_output=True)
            row["exit"], row["outcome"], row["stderr_tail"] = None, "timeout", ""
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "runs_hpc"))
    ap.add_argument("--image", required=True)
    ap.add_argument("--data", default=str(REPO / "data" / "AMT" / "WILLY_DATA"))
    ap.add_argument("--out", default=str(HERE / "exec_hpc.jsonl"))
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    done = set()
    if out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            done.add((r["model"], r["condition"], r["task_id"], r["repeat"]))
    todo = []
    for p in sorted(Path(a.runs).glob("*/B*/code/*__r*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if "response" in rec and (rec["model"], rec["condition"], rec["task_id"], rec["repeat"]) not in done:
            todo.append(p)
    print(f"{len(todo)} scripts to run ({len(done)} already done)", flush=True)
    with out.open("a", encoding="utf-8") as fh, cf.ThreadPoolExecutor(a.workers) as ex:
        for i, row in enumerate(ex.map(lambda p: run_one(p, a.image, Path(a.data), a.timeout), todo), 1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
