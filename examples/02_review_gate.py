"""Show the validation layer and the review gate of pyCSAMT 2.6.5.

The orchestrator runs offline (no language model). A field inversion is
never executed on the first call: the plan is validated and held for
review, and the response carries the SHA-256 hash of the plan. Only a call
that presents that exact hash is released, so changing any parameter
after approval requires a new approval. No numerical step runs in this
example.

    python examples/02_review_gate.py
"""
import copy
import tempfile
from pathlib import Path

from pycsamt.agents.orchestrator import WorkflowOrchestratorAgent
from pycsamt.api.agents import AGENT_CONFIG

work = Path(tempfile.mkdtemp(prefix="pycsamt_gate_"))
line_dir = work / "L26"          # an (empty) survey folder that exists
line_dir.mkdir()

REQUEST = ("Run the Occam2D inversion of line L26 with AMA static-shift "
           "correction and rotation to 52.5 degrees")
STEP_PARAMS = {
    "static_shift": {"method": "ama", "half_window": 3,
                     "pband": [1 / 1100, 1 / 10]},        # periods in s
    "rotate": {"strike_deg": 52.5},
    "inversion": {"backend": "occam2d", "method": "mt", "dimension": "2d",
                  "run_external": False, "max_iter": 25,
                  "error_floor": 0.10, "phase_error": 2.86},
}


def payload(data_path, step_params):
    return {"request": REQUEST, "output_dir": str(work / "out"),
            "config": {"data_path": str(data_path),
                       "step_params": step_params}}


with AGENT_CONFIG.offline():
    agent = WorkflowOrchestratorAgent()

    # 1. Validation: settings missing -> refused before any step runs.
    r = agent.execute(payload(line_dir, {}))
    print("missing settings :", r.status, "-", r.error[:70], "...")

    # 2. Validation: data path that does not exist -> refused.
    r = agent.execute(payload(work / "no_such_line", STEP_PARAMS))
    print("missing data     :", r.status, "-", r.error)

    # 3. Review gate: a valid field-inversion plan is held for approval.
    first = agent.execute(payload(line_dir, STEP_PARAMS))
    plan_hash = first.data["approval_plan_hash"]
    events = [e["event"] for e in first.data["provenance"]["events"]]
    print("valid plan       :", first.status, "- workflow",
          first.data["workflow_type"], "- plan", plan_hash[:12], "...")
    print("recorded events  :", ", ".join(events))

    # 4. The approval is bound to the plan: change the strike and re-send
    #    the old hash -> held again, with a new hash.
    changed = copy.deepcopy(STEP_PARAMS)
    changed["rotate"]["strike_deg"] = 55.0
    second = agent.execute(dict(payload(line_dir, changed),
                                approved_plan_hash=plan_hash))
    print("changed strike   :", second.status, "- new plan",
          second.data["approval_plan_hash"][:12], "...")
