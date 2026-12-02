"""Agent-driven Occam2D inversion of Baohuashan L26, compared with the manual run.

A natural-language request plus explicit scientific settings goes through the
WorkflowOrchestratorAgent offline (no LLM). The first call must stop at the
review gate without dispatching any step; the exact plan hash is then
approved and the workflow executes. Outputs are compared array-by-array with
the direct-library run written by ``field_baohuashan_manual.py``.

The approval here is given by this script (a software actor), not by a human
participant; the paper says so.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))

REQUEST = ("Run the Occam2D inversion of line L26PLT (Baohuashan AMT): AMA static-shift "
           "correction in the 10-1100 Hz band, rotation to the 52.5 degree strike, joint "
           "TE+TM with 10% resistivity and 2.86 degree phase error floors, 25 iterations.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manual", required=True, help="manual run directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    manual = json.loads((Path(a.manual) / "run_record.json").read_text())
    st = manual["settings"]

    binary = REPO / "pycsamt" / "models" / "occam2d" / "_source" / "Occam2D.exe"
    step_params = {
        "static_shift": {"method": "ama", "half_window": 3,
                         "pband": [1.0 / st["fmax"], 1.0 / st["fmin"]]},
        "rotate": {"strike_deg": st["strike"], "overwrite": True},
        "inversion": {
            "backend": "occam2d", "method": "mt", "dimension": "2d",
            "run_external": True, "max_iter": st["max_iter"],
            "error_floor": st["err_rho"], "phase_error": st["err_phase"],
            "backend_options": {
                "modes": ["TE", "TM"], "freq_min": st["fmin"], "freq_max": st["fmax"],
                "n_layers": st["n_layers"], "max_depth": st["max_depth"],
                "cell_size_horizontal": st["cell_x"], "depth_scale": st["depth_scale"],
                "cell_size_vertical_top": st.get("top_cell", 10.0),
                "phase_quadrant": list(st["quadrant"]),
                "binary_path": str(binary), "runner": {"timeout": 6 * 3600},
            },
        },
    }
    payload = {"request": REQUEST, "output_dir": str(out / "workflow"),
               "config": {"data_path": str(REPO / "data/AMT/WILLY_DATA" / manual["line"]),
                          "step_params": step_params}}
    (out / "request.json").write_text(json.dumps(payload, indent=2))

    from pycsamt.agents.orchestrator import WorkflowOrchestratorAgent
    from pycsamt.api.agents import AGENT_CONFIG

    with AGENT_CONFIG.offline():
        agent = WorkflowOrchestratorAgent()
        blocked = agent.execute(payload)
        prov0 = blocked.data.get("provenance", {}) if blocked.data else {}
        dispatched_before = [e for e in prov0.get("events", []) if e.get("event") == "dispatch_started"]
        approval = (blocked.data or {}).get("approval_plan_hash")
        (out / "blocked_record.json").write_text(json.dumps(
            {"status": blocked.status, "error": blocked.error,
             "workflow": (blocked.data or {}).get("workflow_type"),
             "provenance": prov0}, indent=2, default=str))
        if blocked.status != "needs_review" or not approval:
            raise SystemExit(f"expected review gate, got {blocked.status}: {blocked.error}")
        result = agent.execute(dict(payload, approved_plan_hash=approval))

    prov = (result.data or {}).get("provenance", {})
    (out / "run_provenance.json").write_text(json.dumps(prov, indent=2, default=str))
    inv = ((result.data or {}).get("step_results") or {}).get("inversion")

    # ── compare with the manual route ────────────────────────────────────
    mdir = Path(a.manual) / "occam"
    adir = out / "workflow"
    cand = [p.parent for p in adir.rglob("OccamDataFile.dat")]
    comp = {"agent_occam_dir": str(cand[0]) if cand else None}
    if cand:
        adir = cand[0]
        comp["data_file_identical"] = (mdir / "OccamDataFile.dat").read_bytes().split(b"\n", 3)[3:] == \
            (adir / "OccamDataFile.dat").read_bytes().split(b"\n", 3)[3:]
        mi = sorted(mdir.glob("ITER*.iter")); ai = sorted(adir.glob("ITER*.iter"))
        comp["n_iter_files"] = [len(mi), len(ai)]
        from pycsamt.models.occam2d.startup import OccamIter
        if mi and ai:
            m, g = OccamIter.read(mi[-1]), OccamIter.read(ai[-1])
            comp["final_iteration"] = [int(m.iteration), int(g.iteration)]
            comp["final_misfit"] = [float(m.misfit_value), float(g.misfit_value)]
            comp["max_abs_param_diff_log10"] = float(np.max(np.abs(m.param_values - g.param_values)))
            mr = sorted(mdir.glob("RESP*.resp"))[-1]; ar = sorted(adir.glob("RESP*.resp"))[-1]
            comp["max_abs_response_diff"] = float(np.max(np.abs(np.loadtxt(mr) - np.loadtxt(ar))))
    events = prov.get("events", [])
    record = {
        "request": REQUEST,
        "blocked_status": blocked.status,
        "dispatched_before_approval": len(dispatched_before),
        "approval_hash": approval,
        "approval_actor": "this script (software actor), not a human participant",
        "status": result.status, "error": result.error,
        "workflow_type": (result.data or {}).get("workflow_type"),
        "warnings": result.warnings,
        "dispatched_steps": [e.get("step") for e in events if e.get("event") == "dispatch_started"],
        "language_transport_attempts": sum(e.get("event") == "language_transport_attempt" for e in events),
        "comparison_with_manual": comp,
        "source_hashes": {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() for p in (
            "pycsamt/agents/orchestrator.py", "pycsamt/agents/static_shift.py",
            "pycsamt/agents/tensor_rotation.py", "pycsamt/inversion/backends/occam2d.py",
            "pycsamt/models/occam2d/data.py")},
    }
    (out / "result.json").write_text(json.dumps(record, indent=2, default=str))
    print(json.dumps({k: record[k] for k in ("blocked_status", "dispatched_before_approval", "status",
                                             "workflow_type", "dispatched_steps", "comparison_with_manual")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
