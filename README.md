# pyCSAMT-Agent

**Experiment, analysis and figure code for the paper**
*pyCSAMT-Agent: A Code-Aware Retrieval-Augmented Framework for
Reproducible Electromagnetic Processing and Inversion*
(submitted to *Computers & Geosciences*).

[![pyCSAMT 2.6.5](https://img.shields.io/badge/pyCSAMT-2.6.5-blueviolet)](https://pypi.org/project/pycsamt/2.6.5/)
[![Code DOI](https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.24493348-blue)](https://doi.org/10.5281/zenodo.24493348)
[![Data DOI](https://img.shields.io/badge/data%20DOI-10.5281%2Fzenodo.24577789-blue)](https://doi.org/10.5281/zenodo.24577789)
[![Licence: LGPL-3.0-or-later](https://img.shields.io/badge/licence-LGPL--3.0--or--later-green)](LICENSE)

pyCSAMT-Agent turns a geophysical request, such as *"rotate line L26 to
52.5 degrees and invert TE and TM with Occam2D"*, into a typed plan that
is validated, cross-checked and, when needed, approved by the user before
any numerical code runs. Every step is recorded so that a run can be
replayed in another environment. The agent is part of the open-source
package [pyCSAMT](https://github.com/earthai-tech/pycsamt); the paper
uses release **2.6.5** (tag `v2.6.5`, commit `0676ede2`).

This repository holds what the paper adds on top of that release: the
language-model experiment harness, the scoring, gate and statistics
scripts, the independent request set, the retrieval evaluation, the
cross-platform replay, the field-case and figure scripts, and the
cluster job scripts. It reproduces the paper's numbers from the stored
records without calling a language model.

## Contents

- [Installation](#installation)
- [Repository layout](#repository-layout)
- [Paper tables and figures](#paper-tables-and-figures)
- [Data and archives](#data-and-archives)
- [Quick test](#quick-test)
- [Licence and citation](#licence-and-citation)
- [How to run the test](#how-to-run-the-test)

## Installation

pyCSAMT 2.6.5 supports Python 3.9 and newer; Python 3.10 to 3.12 is
recommended.

```bash
git clone https://github.com/earthai-tech/pycsamt-agent.git
cd pycsamt-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # pycsamt==2.6.5 and numpy
```

## Repository layout

| Path | Contents |
|---|---|
| `quick_test.py` | Offline quick test of the repository (see below) |
| `E2/` | Independent request set: 120 frozen requests (`frozen/requests.jsonl`), the labels of the external author, the blind second rater and the adjudicator, SHA-256 manifests, the rater workbooks (`kit/`) and the ingest and agreement scripts |
| `experiments/llm/` | Language-model harness, plan scoring, validation gate, sandbox execution and paired statistics; development requests and labels (`data/`); scored plans, gate outcomes, sandbox results and the stored outputs of the statistics scripts (`*.txt`) |
| `experiments/retrieval/` | Retrieval evaluation (`e3_retrieval.py`), frozen index manifest, summary and per-query results |
| `replay/` | Docker environment of the cross-platform replay and the records of the replayed L26 run (`record/`: plan, agent trace, environment, output manifest, provenance and replay checks) |
| `scripts/` | Field cases (Baohuashan L26, KAP03 against MTpy, Broken Hill ModEM) and the figure scripts, with a shared style (`nature_style.py`) |
| `hpc/` | SLURM job scripts used on the cluster; site paths are placeholders |
| `MANIFEST_sha256.txt` | SHA-256 of every file that is byte-identical to the Zenodo data record |

## Paper tables and figures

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

## Data and archives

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
  is the root of this repository. The retrieval evaluation (Table 1) uses
  the benchmark in that checkout (`paper_repro/benchmark/v2.0.0`), an
  index built with `python -m pycsamt.assistant.rag build`, and the
  `nomic-embed-text` model served by Ollama (`run_e3.sh`).
- **Language models:** re-running the generations needs Ollama 0.32.15
  for the local models (qwen2.5-coder:7b, llama3.1:8b, gemma3:12b) or the
  provider's API for gemma-4-31b-it, with the settings stored in each
  generation record. No API key or credential is stored in this
  repository.

## Quick test

`quick_test.py` runs offline in well under a minute and needs no network,
API key or field data. It checks that:

1. every archived record in this repository is byte-identical to the
   Zenodo data record (`MANIFEST_sha256.txt`);
2. the statistics scripts, run again on the stored records, print exactly
   the stored output behind Tables 2 and 4 and the gate numbers on the
   independent requests;
3. the offline router of the installed pyCSAMT 2.6.5 gives the archived
   intent and workflow for all 120 independent requests.

## Licence and citation

Code: GNU Lesser General Public License v3.0 or later
([`LICENSE`](LICENSE)), as for pyCSAMT. Data and documentation: CC BY 4.0.

If you use this repository, please cite the paper, the pyCSAMT release
(10.5281/zenodo.24493348) and the evaluation data
(10.5281/zenodo.24577789). Citation metadata are in
[`CITATION.cff`](CITATION.cff).

Contact: Kouao Laurent Kouadio, kouadio.laurent@inphb.ci.

## How to run the test

From the repository root, with the environment of the
[Installation](#installation) section active:

```bash
python quick_test.py
```

The script prints one line per check and ends with

```
ALL CHECKS PASSED in 16 s
```

(the time depends on the machine). It exits with status 0 when every
check passes and 1 otherwise. To reproduce one result on its own, run its
script from `experiments/llm`, for example:

```bash
cd experiments/llm
python e2_adjudicated_stats.py     # Table 4, three local models
python e2_gate_groups.py           # gate on the independent requests
```
