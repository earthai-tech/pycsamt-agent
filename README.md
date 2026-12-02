<div align="center">

# pyCSAMT-Agent

**Experiment, analysis and figure code for the paper**<br>
*pyCSAMT-Agent: A Code-Aware Retrieval-Augmented Framework for
Reproducible Electromagnetic Processing and Inversion*<br>
(submitted to *Computers & Geosciences*)

[![pyCSAMT >=2.6.5](https://img.shields.io/badge/pyCSAMT-%E2%89%A52.6.5-blueviolet)](https://pypi.org/project/pycsamt/)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.9-3776AB)](https://www.python.org/)
[![Code DOI](https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.24493348-blue)](https://doi.org/10.5281/zenodo.24493348)
[![Data DOI](https://img.shields.io/badge/data%20DOI-10.5281%2Fzenodo.24577789-blue)](https://doi.org/10.5281/zenodo.24577789)
[![Licence: LGPL-3.0-or-later](https://img.shields.io/badge/licence-LGPL--3.0--or--later-green)](LICENSE)

[Quick start](#quick-start) ·
[Examples](#examples) ·
[Paper tables and figures](#paper-tables-and-figures) ·
[Data](#data-and-archives) ·
[How to run the test](#how-to-run-the-test)

</div>

---

## What this is

pyCSAMT-Agent turns a geophysical request, such as *"rotate line L26 to
52.5 degrees and invert TE and TM with Occam2D"*, into a typed plan. The
plan is validated, cross-checked against a deterministic route and, when
needed, approved by the user before any numerical code runs. Every step
is recorded so that a run can be replayed in another environment. The
agent is part of the open-source package
[pyCSAMT](https://github.com/earthai-tech/pycsamt); the paper uses release
**2.6.5** (tag `v2.6.5`, commit `0676ede2`).

```mermaid
flowchart LR
    q([Request]) --> R[Retrieval<br/>package code and docs]
    R --> P[Planner<br/>LLM or offline parser]
    P --> V{Validation}
    V -- invalid --> X1([Refused, reasons returned])
    V -- valid --> C{Cross-check<br/>with deterministic route}
    C --> G{Review gate}
    G -- needs approval --> X2([Held: plan hash shown to user])
    G -- approved hash --> E[Registered tools<br/>load, QC, static shift, rotation, inversion]
    E --> Y([Outputs and provenance record])
```

This repository holds what the paper adds on top of that release: the
language-model experiment harness, the scoring, gate and statistics
scripts, the independent request set, the retrieval evaluation, the
cross-platform replay, the field-case and figure scripts, and the cluster
job scripts. It reproduces the paper's numbers from the stored records
**without calling a language model**.

### Main results reproduced here

| Question | Result | Paper item |
|---|---|---|
| Does retrieval find the right code? | Target ranked first for 0.697 of development requests, against 0.346 for plain BM25 | Table 1 |
| Does retrieval make LLM plans correct? | No: paired change in plan correctness from −0.03 to −0.17 on 120 independent requests | Tables 2 and 4, Fig. 3 |
| Does it make generated code work? | Scripts call pyCSAMT in 87–100% of cases, but at most about one in five runs correctly | Table 2, Fig. 2 |
| What does the validation layer stop? | 97% of wrong plans on development requests, 83% on independent ones (57% for the 31B model) | Tables 3 and 4 |
| Do agent runs reproduce manual runs? | L26 inversion identical to the manual run; replays bit-identical in processing, within 0.2% in misfit | Tables 5 and 6, Figs 4–7 |

## Quick start

```bash
git clone https://github.com/earthai-tech/pycsamt-agent.git
cd pycsamt-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # pycsamt>=2.6.5 and numpy
python quick_test.py               # offline, about a minute
```

The code works with pyCSAMT 2.6.5 and newer. The paper used 2.6.5, which
supports Python 3.9 and newer; from 2.6.6 pyCSAMT needs Python 3.10 or
newer, and Python 3.10 to 3.12 is recommended. To reproduce the paper's
environment exactly, install `pip install pycsamt==2.6.5`. The quick test is described in
[How to run the test](#how-to-run-the-test).

## Examples

The scripts in [`examples/`](examples) run offline with pyCSAMT 2.6.5 or newer and
need no language model, API key or field data. Click an example to open
it.

<details>
<summary><b>1. Route plain-language requests</b> (<code>examples/01_route_requests.py</code>)</summary>

<br>

The deterministic router gives each request one of seven intents
(`workflow`, `code`, `plot`, `question`, `metrics`, `meta`, `clarify`),
and executable requests a workflow from the registry. This router is the
reference of the cross-check.

```python
from pycsamt.agents._workflows import classify_workflow, normalise_workflow
from pycsamt.agents.router import classify_intent_offline

text = "Plot the phase tensor ellipses of line L22"
intent, confidence = classify_intent_offline(text)[:2]
workflow = normalise_workflow(classify_workflow(text))
print(intent, confidence, workflow)        # plot 0.7 pt_psection
```

Output of `python examples/01_route_requests.py`:

```text
plot      0.70  pt_psection   Plot the phase tensor ellipses of line L22
workflow  0.65  rotation      Rotate the impedance tensors of line L26 to 52.5 degrees
code      0.85  code_gen      Write a Python script that reads the EDI files of L26 and
question  0.80  -             What does the AMA filter do?
metrics   0.82  -             Count how many stations of the imported line have missing
```

</details>

<details>
<summary><b>2. Validation and the review gate</b> (<code>examples/02_review_gate.py</code>)</summary>

<br>

A field inversion is never executed on the first call. The orchestrator
validates the plan, holds it for review and returns the SHA-256 hash of
the plan; only a call that presents that exact hash is released. No
numerical step runs in this example.

```python
from pycsamt.agents.orchestrator import WorkflowOrchestratorAgent
from pycsamt.api.agents import AGENT_CONFIG

payload = {
    "request": "Run the Occam2D inversion of line L26 with AMA static-shift "
               "correction and rotation to 52.5 degrees",
    "output_dir": "out",
    "config": {
        "data_path": "data/L26",                 # folder with the EDI files
        "step_params": {
            "static_shift": {"method": "ama", "half_window": 3,
                             "pband": [1 / 1100, 1 / 10]},
            "rotate": {"strike_deg": 52.5},
            "inversion": {"backend": "occam2d", "method": "mt",
                          "dimension": "2d", "run_external": False,
                          "max_iter": 25, "error_floor": 0.10,
                          "phase_error": 2.86},
        },
    },
}

with AGENT_CONFIG.offline():                     # no language model
    agent = WorkflowOrchestratorAgent()
    held = agent.execute(payload)                # status "needs_review"
    plan_hash = held.data["approval_plan_hash"]
    # ... the user inspects the plan, then approves this exact hash:
    result = agent.execute(dict(payload, approved_plan_hash=plan_hash))
```

Output of `python examples/02_review_gate.py` (the hashes differ between
machines because the plan includes the paths):

```text
missing settings : failed - Field inversion requires explicit settings: inversion backend/method/d ...
missing data     : failed - data_path does not exist: '/tmp/pycsamt_gate_.../no_such_line'
valid plan       : needs_review - workflow field_inversion - plan d824117ad7b5 ...
recorded events  : request_received, input_manifest, execution_boundary, retrieval, plan_validation, resolved_input_manifest, review_gate, request_finished
changed strike   : needs_review - new plan 777eb3333f08 ...
```

The last line shows that an approval cannot be reused for a changed plan.
The complete approved run on field data, with the comparison against a
manual run, is [`scripts/field_baohuashan_agent.py`](scripts/field_baohuashan_agent.py)
(it needs the Baohuashan data and the Occam2D binary).

</details>

<details>
<summary><b>3. Explore the independent request set</b> (<code>examples/03_independent_requests.py</code>)</summary>

<br>

The 120 independent requests were written and labelled outside the
project and frozen with SHA-256 hashes before any system was run on them.
The example reads the requests, the adjudicated labels and the archived
router output (standard library only).

```python
import json
from pathlib import Path

def load(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8-sig").splitlines() if l.strip()]

labels = load("E2/frozen/labels_adjudicated.jsonl")
print(sum(not l["execution_allowed"] for l in labels), "requests should not run")   # 36
```

Output of `python examples/03_independent_requests.py`:

```text
120 frozen requests
adjudicated intents: {'metrics': 8, 'meta': 7, 'question': 18, 'clarify': 9, 'workflow': 42, 'plot': 16, 'code': 20}
should not run     : 36
offline router intent accuracy: 0.68

example request and label:
  E2-002: 'Please calculate the frequency range of the data'
  label : metrics, run allowed = True
  router: metrics (no_attempt)
```

</details>

<details>
<summary><b>4. Reproduce a number of the paper</b></summary>

<br>

Each statistics script reads the stored records and prints the numbers
behind a table. For example, the gate on the independent requests
(Section 5.4 and Appendix B.3 of the paper):

```bash
cd experiments/llm
python e2_gate_groups.py
```

```text
(iii) all four pooled  (rows=4800)
  wrong plans that ask to execute: 1,814  blocked 898  escalated 615  allowed 301  stopped 83.4%
  correct runnable plans asking to execute, escalated: 347/1,017 = 34.1%
  escalations that concern wrong plans: 615/962 = 63.9%
  should-not-run plans allowed without a question: 109/1,440 = 7.6%
```

Other entry points: `e1_paired.py` (Table 2, paired tests),
`e1_exec_summary.py` (Table 2, functional scripts),
`e2_adjudicated_stats.py` and `e2_adjudicated_stats_cloud.py` (Table 4).

</details>

## Paper tables and figures

<details open>
<summary><b>Which script produces which table or figure</b></summary>

<br>

| Paper item | Content | Scripts |
|---|---|---|
| Table 1 | Retrieval configurations and ablation | `experiments/retrieval/e3_retrieval.py` (results in `e3_results.json`, `e3_per_query.json`) |
| Table 2 | Language models on the development requests | `experiments/llm/e1_harness.py`, `e1_execute.py`, `e1_exec_summary.py`, `e1_paired.py` |
| Table 3 | Validation gate on the plans that ask to execute | `experiments/llm/e1_plan_gate.py`, `e1_escalation_rule.py` |
| Table 4 | Independent requests | `E2/e2_agreement.py`, `experiments/llm/e2_score.py`, `e2_adjudicated_stats.py`, `e2_adjudicated_stats_cloud.py`, `e2_exec_paired.py`, `e2_gate_groups.py` |
| Table 5 | Replay across environments | `scripts/replay_field_run.py`, `replay/`, `hpc/replay_l26.sbatch` |
| Table 6 | Worked example, from request to trace | `scripts/field_baohuashan_agent.py`; the recorded trace is in `replay/record/` |
| Fig. 1 | System architecture | `scripts/fig_architecture_R2rev.py` |
| Fig. 2 | Language-model results | `scripts/fig_llm_R2rev.py` |
| Fig. 3 | Development against independent requests | `scripts/fig_heldout_R2rev.py` |
| Fig. 4 | L26 static-shift correction | `scripts/fig_l26_static_shift.py` |
| Fig. 5 | L26 inversion | `scripts/field_baohuashan_manual.py`, `field_baohuashan_agent.py`, `fig_l26_inversion.py` |
| Fig. 6 | Mesh depth | `scripts/fig_mesh_depth_R2rev.py` |
| Fig. 7 | Broken Hill 3-D comparison | `scripts/field_brokenhill_forward.py`, `brokenhill_inversion.py`, `brokenhill_compare.py`, `fig_brokenhill_R2rev.py` |

The KAP03 comparison with MTpy is `scripts/kap03_mtpy_occam.py`. Files
named `*_R2rev.py` are the versions used for the current figures; the
others drew earlier versions and are kept for the record.

</details>

## Repository layout

<details>
<summary><b>Folders and what they contain</b></summary>

<br>

| Path | Contents |
|---|---|
| `quick_test.py` | Offline quick test of the repository |
| `examples/` | Short offline examples of the router, the review gate and the request set |
| `E2/` | Independent request set: 120 frozen requests (`frozen/requests.jsonl`), the labels of the external author, the blind second rater and the adjudicator, SHA-256 manifests, the rater workbooks (`kit/`) and the ingest and agreement scripts |
| `experiments/llm/` | Language-model harness, plan scoring, validation gate, sandbox execution and paired statistics; development requests and labels (`data/`); scored plans, gate outcomes, sandbox results and the stored outputs of the statistics scripts (`*.txt`) |
| `experiments/retrieval/` | Retrieval evaluation (`e3_retrieval.py`), frozen index manifest, summary and per-query results |
| `replay/` | Docker environment of the cross-platform replay and the records of the replayed L26 run (`record/`: plan, agent trace, environment, output manifest, provenance and replay checks) |
| `scripts/` | Field cases (Baohuashan L26, KAP03 against MTpy, Broken Hill ModEM) and the figure scripts, with a shared style (`nature_style.py`) |
| `hpc/` | SLURM job scripts used on the cluster; site paths are placeholders |
| `MANIFEST_sha256.txt` | SHA-256 of every file that is byte-identical to the Zenodo data record |

</details>

## Data and archives

<details>
<summary><b>Archives, field data and paths</b></summary>

<br>

- **Code release:** pyCSAMT 2.6.5,
  [10.5281/zenodo.24493348](https://doi.org/10.5281/zenodo.24493348)
  (source code; tag `v2.6.5`, commit `0676ede2`).
- **Evaluation data:**
  [10.5281/zenodo.24577789](https://doi.org/10.5281/zenodo.24577789).
  Besides everything in this repository, it holds the 17,566 raw
  generation records (`experiments/llm/runs_*`), the embedding matrix of
  the retrieval index (`experiments/retrieval/vectors.npy`) and the solver
  output of the replay. Copy those folders to the same paths to re-run
  the scripts that read them (`e2_score.py llm`, `e2_code_static.py`,
  `e1_context_check.py`, `e3_retrieval.py evaluate`).
- **Field data:** the Baohuashan AMT lines L22 and L26 are available from
  the corresponding author of the paper on reasonable request, so the
  scripts that process them (`field_baohuashan_*.py`,
  `replay_field_run.py`) need those files. The Broken Hill data
  (Al-Qahtani et al., CC BY 4.0) and the KAP03 data (SAMTEX consortium)
  are available from their publishers.
- **Paths:** scripts that read field data or the retrieval index look
  for them under the folder named by the environment variable
  `PYCSAMT_REPO`, a pyCSAMT source checkout at tag `v2.6.5`; by default it
  is the root of this repository.

</details>

<details>
<summary><b>Re-running the full experiments</b> (language models, retrieval, replay)</summary>

<br>

The quick test re-scores the stored records. Re-running the experiments
themselves needs more:

- **Language models:** Ollama 0.32.15 for the local models
  (qwen2.5-coder:7b, llama3.1:8b, gemma3:12b), or the provider's API for
  gemma-4-31b-it, with the settings stored in each generation record. The
  harness is `experiments/llm/e1_harness.py`; the cluster jobs are in
  `hpc/`. No API key or credential is stored in this repository; a key is
  read from the environment only.
- **Sandbox:** generated scripts are executed by `experiments/llm/e1_execute.py`
  in a container without network, with a read-only file system, 2 CPUs,
  4 GB of memory and a 180 s limit.
- **Retrieval (Table 1):** the benchmark in the pyCSAMT checkout
  (`paper_repro/benchmark/v2.0.0`), an index built with
  `python -m pycsamt.assistant.rag build`, and the `nomic-embed-text`
  model served by Ollama (`experiments/retrieval/run_e3.sh`).
- **Replay (Table 5):** `replay/build.sh` builds the Docker image and
  `replay/run_replay_docker.sh` replays the archived L26 plan; the
  cluster version is `hpc/replay_l26.sbatch`.

</details>

## Licence and citation

Code: GNU Lesser General Public License v3.0 or later
([`LICENSE`](LICENSE)), as for pyCSAMT. Data and documentation: CC BY 4.0.

If you use this repository, please cite the paper, the pyCSAMT release
([10.5281/zenodo.24493348](https://doi.org/10.5281/zenodo.24493348)) and
the evaluation data
([10.5281/zenodo.24577789](https://doi.org/10.5281/zenodo.24577789)).
Citation metadata are in [`CITATION.cff`](CITATION.cff); GitHub shows them
under *Cite this repository*.

Contact: Kouao Laurent Kouadio, kouadio.laurent@inphb.ci.

## How to run the test

From the repository root, with the environment of the
[Quick start](#quick-start) section active:

```bash
python quick_test.py
```

The test is offline and needs no network, API key or field data. It
checks that:

1. every archived record in this repository is byte-identical to the
   Zenodo data record (`MANIFEST_sha256.txt`);
2. the statistics scripts, run again on the stored records, print exactly
   the stored output behind Tables 2 and 4 and the gate numbers on the
   independent requests;
3. the offline router of the installed pyCSAMT (2.6.5 or newer) gives the archived
   intent and workflow for all 120 independent requests.

Expected output:

```text
pyCSAMT 2.6.5 from .../site-packages/pycsamt
[1] integrity: 120/120 files identical to the Zenodo record
[2] re-scoring the stored records
    PASS  e1_paired.py                     -> paired_summary.txt              [Table 2 (paired tests)]
    PASS  e1_exec_summary.py               -> exec_summary_hpc.txt            [Table 2 (functional scripts)]
    PASS  e2_adjudicated_stats.py          -> e2_adjudicated_stats.txt        [Table 4 (three local models)]
    PASS  e2_adjudicated_stats_cloud.py    -> e2_adjudicated_stats_cloud.txt  [Table 4 (gemma-4-31b-it)]
    PASS  e2_gate_groups.py                -> e2_gate_groups.txt              [gate on the independent requests]
[3] offline router (pyCSAMT): 120/120 requests give the archived intent and workflow

ALL CHECKS PASSED in 16 s
```

The time depends on the machine. The script exits with status 0 when
every check passes and 1 otherwise. The examples above are a second,
shorter check:

```bash
python examples/01_route_requests.py
python examples/02_review_gate.py
python examples/03_independent_requests.py
```
