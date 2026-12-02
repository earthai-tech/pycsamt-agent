"""Broken Hill: re-compute the published ModEM response through pyCSAMT.

The published 3-D model (AlQahtani et al. 2026, JGR Solid Earth,
doi:10.1029/2026JB035666; data release doi:10.5281/zenodo.21272106, CC-BY)
is run forward with a locally compiled Mod3DMT through
``pycsamt.models.modem.runner.ModEmRunner.run_forward``. The prediction is
compared datum by datum with the authors' own response file
``BH_31_NLCG_030.dat`` and with the observed data ``BH_31.dat``.

This checks the ModEM execution path of pyCSAMT on real field data against an
independent expert result, without needing a multi-day 3-D inversion.

Usage (repository root)::

    python PAPERS/CAGEO/R2/scripts/field_brokenhill_forward.py --out <dir> [--run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
import os
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
SRC = REPO / "data" / "MT" / "broken-hill" / "final-models"
BIN = REPO / "pycsamt" / "models" / "modem" / "_source" / "3D" / "Mod3DMT.exe"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_modem(path: Path) -> dict:
    """{(period, station, component): (complex value, error)} for every block."""
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip()[0] in "#>":
            continue
        t = line.split()
        if len(t) < 11:
            continue
        key = (round(float(t[0]), 6), t[1], t[7])
        out[key] = (complex(float(t[8]), float(t[9])), float(t[10]))
    return out


def compare(obs: dict, pub: dict, ours: dict) -> dict:
    keys = sorted(set(obs) & set(pub) & set(ours))
    res = {"n_common": len(keys), "n_obs": len(obs), "n_pub": len(pub), "n_ours": len(ours)}
    for name, comps in (("impedance", ("ZXX", "ZXY", "ZYX", "ZYY")), ("tipper", ("TX", "TY"))):
        ks = [k for k in keys if k[2] in comps]
        if not ks:
            continue
        d = np.array([obs[k][0] for k in ks]); e = np.array([obs[k][1] for k in ks])
        p = np.array([pub[k][0] for k in ks]); q = np.array([ours[k][0] for k in ks])
        # ModEM's normalised RMS: real and imaginary parts are separate data.
        def nrms(m):
            r = np.concatenate([(d.real - m.real) / e, (d.imag - m.imag) / e])
            return float(np.sqrt(np.mean(r ** 2)))
        diff = np.abs(q - p)
        scale = np.abs(p)
        res[name] = {
            "n": len(ks),
            "nrms_published_response": nrms(p),
            "nrms_pycsamt_response": nrms(q),
            "max_abs_diff_over_error": float(np.max(diff / e)),
            "median_abs_diff_over_error": float(np.median(diff / e)),
            "median_rel_diff": float(np.median(diff / np.maximum(scale, 1e-12))),
            "p95_rel_diff": float(np.percentile(diff / np.maximum(scale, 1e-12), 95)),
        }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="store_true", help="execute Mod3DMT (hours)")
    ap.add_argument("--np", type=int, default=1, help="MPI ranks (needs an MPI build)")
    ap.add_argument("--binary", default=None, help="Mod3DMT executable (default: vendored)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for f in ("BH_31.dat", "BH_31_NLCG_030.rho", "BH_31_NLCG_030.dat"):
        if not (out / f).exists():
            shutil.copy2(SRC / f, out / f)

    record = {
        "dataset": "Broken Hill (AlQahtani et al. 2026), CC-BY, doi:10.5281/zenodo.21272106",
        "inputs": {f: sha256(out / f) for f in ("BH_31.dat", "BH_31_NLCG_030.rho", "BH_31_NLCG_030.dat")},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "processor": platform.processor()},
    }
    binary = Path(a.binary).resolve() if a.binary else BIN
    record["binary"], record["binary_sha256"] = str(binary), sha256(binary)
    record["n_procs"] = a.np
    pred = out / "pycsamt_forward.dat"
    if a.run and not pred.exists():
        from pycsamt.models.modem.config import ModEmConfig
        from pycsamt.models.modem.runner import ModEmRunner
        cfg = ModEmConfig()
        cfg.binary_3d = str(binary)
        cfg.mode = "3d"
        runner = ModEmRunner(out, config=cfg)
        t0 = time.time()
        runner.run_forward("BH_31_NLCG_030.rho", "BH_31.dat", output_data=pred.name,
                           mode="3d", use_mpi=a.np > 1, n_procs=a.np, load_result=False)
        record["elapsed_s"] = time.time() - t0
    if pred.exists():
        record["comparison"] = compare(read_modem(out / "BH_31.dat"),
                                       read_modem(out / "BH_31_NLCG_030.dat"),
                                       read_modem(pred))
    (out / "run_record.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record.get("comparison", "no prediction yet"), indent=1))


if __name__ == "__main__":
    main()
