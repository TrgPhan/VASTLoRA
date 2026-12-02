# RIFT

**Calibration-assisted refinement of federated LoRA updates**

RIFT refines delayed client updates before they enter a federated server model.
It represents each LoRA innovation in its incoming singular bases, initializes
a diagonal anchor from calibration gradients, and fits a bounded full core.
A separate calibration split selects or rejects the rank-projected candidate.
The monitor split records the outcome; it does not choose the update.

This repository contains the method, an asynchronous simulator, baseline
implementations, experiment configurations, tests, and Kaggle notebooks for
Qwen2.5. The repository retains its original **VASTLoRA** name; the Python
package is **`riftlora`**.

![RIFT pipeline: delayed client return, innovation decomposition, component scoring, bounded core fitting, candidate evaluation, and server acceptance or rejection.](docs/assets/rift_pipeline.png)

[Kaggle notebooks](notebooks/README.md) |
[1.5B results](docs/week8/rift_core_final_results_board_vi.md) |
[3B results](docs/week8/week8_qwen3b_fedlora_rift_confirmation_results_vi.md) |
[Evidence and remaining checks](docs/research_completion_status_vi.md)

## Method names

The publication names and historical configuration identifiers differ. Use the
identifiers below when selecting methods in scripts. Notebook variant selectors
can use different aliases, such as `core` and `diag`; follow their settings cell.

| Name in the manuscript | Method identifier | Server refinement |
|---|---|---|
| RIFT | `rift_core` | Learn a full core in the incoming left and right singular bases |
| RIFT-Diag | `rift_diag` | Learn only the diagonal coefficients in those bases |
| RIFT-Filter | `rift` | Filter incoming components without full-core fitting |
| No-repair | `rift_core` with `radius=0` | Keep the gradient-selected anchor; retain candidate selection |

No-repair is not raw aggregation. Likewise, `server_lora` still uses client
updates, whereas `server_only` disables client optimization. These controls
answer different questions.

## Start with Kaggle

Enable Internet and select **GPU T4 x2**. Read the settings cell before launching
training: notebooks preserve different historical protocols and source snapshots.
For the matched Week 8 notebooks, the two GPUs run independent jobs, one per GPU;
they are not a single pooled 32 GB device.

| Experiment | Notebook |
|---|---|
| Week 8, 3B FedLoRA and RIFT comparison | [3B confirmation](notebooks/kaggle_qwen_3b_week8_fedlora_rift_confirmation.ipynb) |
| Week 8, 1.5B No-repair and Server-LoRA controls | [Matched controls](notebooks/kaggle_qwen_1_5b_week8_no_repair_server_lora.ipynb) |
| 1.5B attribution and staleness controls | [Causal study](notebooks/kaggle_qwen_1_5b_rift_causal_confirmation.ipynb) |
| Week 9, generation experiments | [Generation](notebooks/kaggle_qwen_1_5b_rift_week9_generation.ipynb) |

The 3B and matched-control notebooks expose task, variant, and seed selection.
They validate completed jobs before skipping them. To resume on a new Kaggle
session, restore the previous output artifacts as described in the notebook;
files left only in an expired session cannot be recovered by the runner.
The QNLI *remaining confirmation* notebook in the notebook index is a historical
16-job continuation, not a new full benchmark.

## Local setup

Use Python 3.10 or newer in an isolated environment. Install a PyTorch build
appropriate for the machine before installing the GPU extras. Kaggle notebooks
include their own environment setup; use that setup when reproducing a pinned run.

```bash
git clone https://github.com/TrgPhan/VASTLoRA.git
cd VASTLoRA
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,scale,generation]"
```

Validate a small experiment plan without loading a model, downloading data, or
starting training:

```bash
python scripts/run_rift_causal_study.py --suite attribution --phase smoke --task qnli --variant core --dry-run
```

This checks the plan, not numerical behavior or GPU capacity. Run the targeted
tests for the core and the matched-control notebook separately:

```bash
python -m pytest tests/test_core_repair.py tests/test_week8_matched_controls_notebook.py
```

For frozen plans, source snapshots, and execution commands, see the
[causal experiment runbook](docs/week9/rift_core_causal_experiment_runbook_vi.md).
Confirmation requires an audit of evaluation-data use, not merely a new seed.

## Experiments and results

The main classification setting uses four simulated clients, heterogeneous
LoRA ranks, label-shard non-IID partitions, and delayed returns. The reported
Week 8 model runner applies updates immediately; it is not a distributed
deployment or a buffered aggregation benchmark.

| Cohort | Model | Seed coverage | Evaluation views |
|---|---|---|---|
| Main Week 8 confirmation | Qwen2.5-1.5B-Instruct | 6101 through 6106 | SST-2, QNLI, MNLI-m, MNLI-mm |
| Week 8 scale study | Qwen2.5-3B-Instruct | 6101 through 6103 | SST-2, QNLI, MNLI-m, MNLI-mm |

Reports include accuracy, class-normalized NLL, harmful-update rate, and
late-harmful-update rate. Harm is measured on the monitoring split; a low rate
does not by itself establish higher held-out accuracy. MNLI-m and MNLI-mm are
two evaluation views, not two independent training tasks.

Keep model size, seed cohort, protocol, and implementation revision separate
when comparing results. In the 3B study, the full-core method has the lowest mean
NLL among the reported methods on QNLI and both MNLI views; it does not lead
accuracy on every view. Full tables and per-cohort qualifications are in the
linked result reports.

Baseline fidelity is documented separately:
[FedAvg-LoRA and FFA-LoRA](docs/week8/fedavg_ffa_fidelity_vi.md),
[spectral FedLoRA baselines](docs/week8/spectral_fedlora_fidelity_vi.md), and
[corrected factor-baseline results](docs/week8/week8_factor_kaggle_recovery_results_vi.md).
An adapted simulator control should not be read as a complete reproduction of
the original paper's training protocol.

## Repository layout

| Path | Contents |
|---|---|
| `src/riftlora/` | Low-rank algebra, aggregation, data partitioning, model integration |
| `configs/` | Experiment matrices and model settings |
| `scripts/` | Runners, analyses, notebook builders, remote execution tools |
| `notebooks/` | Kaggle entry points and their setup instructions |
| `tests/` | Unit, integration, and protocol regression tests |
| `docs/week8/`, `docs/week9/` | Results, fidelity reviews, and runbooks |
| `docs/assets/` | Repository illustrations |

Raw outputs, checkpoints, credentials, local thesis sources, and compiled
manuscripts are excluded from Git. Result reports are published, but a fresh
clone does not include every underlying `result.json`. Analyses that require
those files need the corresponding experiment artifacts.

## Reproducibility

Record the resolved code commit or source snapshot, model and dataset revisions,
configuration, seed, and hardware for every new experiment. Preserve the original
per-run files and report every seed in the declared cohort. Development results,
partial runs, and historical results from different implementations should remain
separately labeled.

The research guides retain earlier development stages. For current execution,
prefer the notebook settings and linked runbooks over a historical guide.
