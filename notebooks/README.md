# Kaggle notebooks

`kaggle_qwen_3b_mtip_scale.ipynb` runs the memory-bounded Qwen2.5-3B benchmark on
Kaggle T4x2. Enable Internet and select the T4x2 accelerator before running all
cells. The default `pilot` mode smoke-tests leakage-controlled residual tuning
and one confirmation seed. Set `RUN_MODE = "full"` to tune on a holdout removed
from client training, freeze one target variant, and run the five-seed Pareto
gate on the full SST-2 validation set.

The notebook clones and checks out runner commit `01e5d63`, records the resolved
commit in every result, and writes CSV, JSON, Markdown, plots, and a downloadable
ZIP under `/kaggle/working/riftlora-3b-results`. Updated runs also write
per-example NLL debug CSVs and worst-regression tables under
`/kaggle/working/riftlora-3b-results/summary/nll_debug`.

The gate reports sequence NLL, label-only NLL, EOS NLL, binary candidate NLL,
Brier score, balanced accuracy, and paired confidence intervals. Tuning
artifacts and the frozen target are stored under
`/kaggle/working/riftlora-3b-results/tuning`.

`kaggle_qwen_3b_vast_slice_matrix.ipynb` runs the follow-up Qwen2.5-3B
slice-matrix benchmark for the revised VAST question. It checks three regimes:
IID homogeneous rank, IID heterogeneous rank, and non-IID high-staleness
heterogeneous rank. The notebook compares `raw`, `freshness`, `vast`, and
`mtip`, then writes paired NLL/calibration/accuracy summaries and a VAST
hard-slice verdict under `/kaggle/working/riftlora-3b-slice-results/slice_summary`.

`kaggle_qwen_3b_week1_competitor_board.ipynb` runs the same 3B reproduced
baseline family (`raw`, `fedex`, `freshness`, `fedrot`, `vast`, `mtip`) and
builds a Week 1 competitor board next to literature targets such as GLoRA,
FedRot-LoRA, FLoRG, FedEx-LoRA, SDFLoRA, FSLoRA, and AlignFed. `fedex` and
`fedrot` are matched-simulator ports of the public-code external baselines;
remaining paper rows stay reference-only unless they have been ported into the
matched simulator, so the notebook can judge whether the current VAST result is
strong enough without overclaiming against incompatible paper numbers.

`kaggle_qwen_3b_rift_week8_classification_matrix.ipynb` is the reproducible
Week 8 entry point for the RIFT thesis. It clones the GitHub repository,
installs the current code, runs the tests, and launches the SST-2/QNLI/MNLI
classification matrix with two one-GPU workers when T4x2 is available. Use
`smoke` for a quick check, `focused` for the five-control hard-slice comparison,
and `full` for the complete 576-run acceptance matrix. Large runs can be split
deterministically with `SHARD_COUNT` and `SHARD_INDEX`. Results, best-observed
descriptive scores, provenance checks, and the analyzer verdict are packaged as
a ZIP under `/kaggle/working`.

`kaggle_qwen_3b_week8_fedlora_rift_confirmation.ipynb` is the focused 3B scale
counterpart to the final Week 8 confirmation protocol. It preserves the four
GLUE tasks, non-IID high-staleness regime, held-out slices, training budget,
calibration, and metrics while changing only the backbone to pinned
Qwen2.5-3B-Instruct. The settings cell exposes explicit `VARIANTS`, `SEEDS`,
`NUM_SEEDS`, task selection, sharding, and T4x2 workers for raw, FedRot,
FLoRA-LoRA, FedAvg-LoRA, FlexLoRA, RIFT, RIFT-Core, and RIFT-Diag. Completed
jobs are validated and resumed individually.

`kaggle_qwen_1_5b_rift_qnli_remaining_confirmation.ipynb` resumes the current
Qwen2.5-1.5B confirmation cohort on Kaggle T4x2. It pins commit `5d34c84` and
runs only the 16 missing QNLI cells: RIFT seeds 6103-6106 and all six seeds for
RIFT-Diag and RIFT-Core. Its output ZIP preserves the confirmation directory
layout for merging with the completed local SST-2 and QNLI baselines.

`kaggle_qwen_1_5b_rift_mnli_m_confirmation.ipynb` and
`kaggle_qwen_1_5b_rift_mnli_mm_confirmation.ipynb` run the complete 48-cell
matched and mismatched MNLI confirmation tasks. Both use two one-GPU workers,
resume exact completed results, support deterministic notebook sharding, and
package task-scoped outputs for merging into the same confirmation cohort.

`kaggle_qwen_1_5b_rift_causal_confirmation.ipynb` packages the v2 RIFT-Core
causal study for Kaggle. It restores a pinned source snapshot, runs the real
GLUE data preflight with normalized content-group leakage checks, supports
smoke/development/confirmation modes, and launches at most one worker per GPU
on T4x2. Full training is opt-in and confirmation requires an explicit audit
note; the current preset uses confirmation with `SEEDS = [6102, 6101]`.
The `SEEDS` setting can
select a pre-registered pilot subset, while `None` keeps the full phase cohort;
reduced seed runs must be reported as pilot/development evidence, not a final
confirmation verdict. QNLI smoke is optional by default (`REQUIRE_SMOKE =
False`); enable the guard only when a mandatory smoke artifact is desired.

`kaggle_qwen_1_5b_week8_no_repair_server_lora.ipynb` runs the two missing
causal controls under the original Week 8 confirmation-v3 protocol rather than
the longer causal-v2 protocol. It preserves the four task slices, seeds
6101-6106, 8+32 async returns, calibration budgets, ranks, staleness, model and
dataset revisions. Only `rift_core.radius=0` for No-Repair and the declared
three-step server A/B fitting operator for Server-LoRA differ. The complete
T4x2 cohort contains 48 resumable jobs and emits per-run plus mean/SD tables.

