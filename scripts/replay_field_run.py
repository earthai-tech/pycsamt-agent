"""E5: replay an archived agent field run in another environment and compare.

The archived record (``request.json`` + ``run_provenance.json`` + outputs of
``field_baohuashan_agent.py``) is re-executed through the same offline
WorkflowOrchestratorAgent: the first call must stop at the plan review gate,
the exact plan hash is approved by this script (software actor), and the
workflow runs. Only environment-specific paths are remapped (data directory,
Occam2D binary, output directory); every scientific setting comes from the
record. Input EDI bytes are verified against the archived input manifest.

Comparison against the reference outputs uses the unit-aware tolerance
|q_a - q_b| <= a_q + r_q |q_b| per quantity:

  Z (rotated EDI impedance, mV/km/nT)   a = 1e-9 * max|Z|,  r = 1e-6
  Occam data values (log10 rho, deg)    a = 1e-4,           r = 0
  model parameters (log10 ohm m)        a = 1e-3,           r = 0
  RMS misfit per iteration              a = 0,              r = 1e-3

    python replay_field_run.py --record experiments/field/baohuashan_L26/agent_deep_mesh \
        --binary /path/to/Occam2D --out replay_<env>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import os
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[1]))
if (REPO / "pycsamt").is_dir():  # source checkout; in a container pycsamt is installed
    sys.path.insert(0, str(REPO))
TOL = {"Z": (None, 1e-6), "data": (1e-4, 0.0), "model": (1e-3, 0.0), "rms": (0.0, 1e-3)}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _cmp(name, a, b, atol, rtol):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return {"quantity": name, "shape_mismatch": [list(a.shape), list(b.shape)], "pass": False}
    d = np.abs(a - b)
    scale = np.abs(b)
    if atol is None:  # relative-to-range absolute floor (complex Z)
        atol = 1e-9 * float(np.nanmax(scale)) if scale.size else 0.0
    ok = np.all((d <= atol + rtol * scale) | (np.isnan(a) & np.isnan(b)))
    rel = d / np.where(scale > 0, scale, np.nan)
    return {"quantity": name, "n": int(a.size), "max_abs_diff": float(np.nanmax(d)) if d.size else 0.0,
            "max_rel_diff": float(np.nanmax(rel)) if np.isfinite(rel).any() else 0.0,
            "atol": atol, "rtol": rtol, "pass": bool(ok)}


def _occam_numbers(path: Path) -> np.ndarray:
    lines = path.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.upper().startswith("DATA BLOCKS"))
    rows = [l.split() for l in lines[i + 2:] if l.strip()]
    return np.array([[float(x) for x in r] for r in rows])


def compare(ref: Path, new: Path) -> list[dict]:
    from pycsamt.models.occam2d.startup import OccamIter
    from pycsamt.site import Site

    out = []
    zr, zn = [], []
    for e in sorted(ref.glob("*_rot.edi")):
        zr.append(np.asarray(Site.from_edi(str(e)).z))
        zn.append(np.asarray(Site.from_edi(str(new / e.name)).z))
    out.append(_cmp("Z_rotated", np.concatenate(zn), np.concatenate(zr), *TOL["Z"]))
    out.append(_cmp("occam_data", _occam_numbers(new / "OccamDataFile.dat"),
                    _occam_numbers(ref / "OccamDataFile.dat"), *TOL["data"]))
    ri = [p for p in sorted(ref.glob("ITER*.iter")) if p.name != "ITER00.iter"]  # ITER00 = startup
    ni = [p for p in sorted(new.glob("ITER*.iter")) if p.name != "ITER00.iter"]
    out.append({"quantity": "n_iterations", "ref": len(ri), "new": len(ni), "pass": len(ri) == len(ni)})
    k = min(len(ri), len(ni))
    if k:
        rr = [OccamIter.read(p) for p in ri[:k]]
        nn = [OccamIter.read(p) for p in ni[:k]]
        out.append(_cmp("rms_history", [x.misfit_value for x in nn], [x.misfit_value for x in rr], *TOL["rms"]))
        out.append(_cmp("model_final_log10rho", nn[-1].param_values, rr[-1].param_values, *TOL["model"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare-only", help="existing replay output dir: only redo the comparison")
    ap.add_argument("--data-root", default=str(REPO / "data" / "AMT" / "WILLY_DATA"))
    a = ap.parse_args()
    rec_dir, out = Path(a.record).resolve(), Path(a.out).resolve()
    if a.compare_only:
        rec = json.loads((Path(a.compare_only) / "replay_record.json").read_text())             if (Path(a.compare_only) / "replay_record.json").exists() else {}
        new_w = next(p.parent for p in (Path(a.compare_only) / "workflow").rglob("OccamDataFile.dat"))
        rec["checks"] = compare(rec_dir / "workflow", new_w)
        rec["all_pass"] = rec.get("inputs_match_archived_manifest", True) and all(c["pass"] for c in rec["checks"])
        (Path(a.compare_only) / "replay_record.json").write_text(json.dumps(rec, indent=2, default=str))
        for c in rec["checks"]:
            print(c)
        return
    out.mkdir(parents=True, exist_ok=False)
    payload = json.loads((rec_dir / "request.json").read_text())
    prov = json.loads((rec_dir / "run_provenance.json").read_text())

    # ── remap environment-specific paths only ─────────────────────────────
    old_data = Path(payload["config"]["data_path"].replace("\\", "/"))
    data = Path(a.data_root) / old_data.name
    payload["config"]["data_path"] = str(data)
    payload["output_dir"] = str(out / "workflow")
    opts = payload["config"]["step_params"]["inversion"]["backend_options"]
    opts["binary_path"] = str(Path(a.binary).resolve())

    # ── input bytes must equal the archived manifest ──────────────────────
    man = next(e for e in prov["events"] if e["event"] == "input_manifest")
    files = dict(man["inputs"]["config.data_path"]["files"])
    now = {p.name: _sha(p) for p in data.glob("*.edi")}
    inputs_ok = now == files

    from pycsamt.agents.orchestrator import WorkflowOrchestratorAgent
    from pycsamt.api.agents import AGENT_CONFIG

    with AGENT_CONFIG.offline():
        agent = WorkflowOrchestratorAgent()
        blocked = agent.execute(payload)
        approval = (blocked.data or {}).get("approval_plan_hash")
        if blocked.status != "needs_review" or not approval:
            raise SystemExit(f"expected review gate, got {blocked.status}: {blocked.error}")
        result = agent.execute(dict(payload, approved_plan_hash=approval))
    (out / "run_provenance.json").write_text(json.dumps((result.data or {}).get("provenance", {}),
                                                         indent=2, default=str))
    ref_w = rec_dir / "workflow"
    new_w = next((p.parent for p in (out / "workflow").rglob("OccamDataFile.dat")), out / "workflow")
    checks = compare(ref_w, new_w)
    import pycsamt
    import scipy
    record = {
        "record": str(rec_dir), "inputs_match_archived_manifest": inputs_ok, "n_inputs": len(now),
        "blocked_status": blocked.status, "status": result.status,
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "numpy": np.__version__, "scipy": scipy.__version__,
                        "pycsamt": getattr(pycsamt, "__version__", "?"),
                        "blas": _blas(), "binary": opts["binary_path"],
                        "binary_sha256": _sha(Path(opts["binary_path"]))},
        "checks": checks, "all_pass": inputs_ok and all(c["pass"] for c in checks),
    }
    (out / "replay_record.json").write_text(json.dumps(record, indent=2, default=str))
    print(json.dumps({k: record[k] for k in ("inputs_match_archived_manifest", "status", "all_pass")}))
    for c in checks:
        print(c)


def _blas() -> str:
    try:
        cfg = np.show_config(mode="dicts")  # numpy >= 1.25
        return str(cfg.get("Build Dependencies", {}).get("blas", {}).get("name"))
    except Exception:  # noqa: BLE001
        return "unknown"


if __name__ == "__main__":
    main()
