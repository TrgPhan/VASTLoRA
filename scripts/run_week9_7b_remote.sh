#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
# Some Vast.ai images cannot route to huggingface.co directly. Keep the
# endpoint configurable so a mirror can be used without changing experiment logic.
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# Avoid Xet CAS authentication/routing on mirrors; use regular HTTP/LFS files.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
# Keep CPU-side tokenization/SVD responsive without letting BLAS spawn 96 threads
# for the small rank matrices used by this experiment.
threads="$(nproc)"
if (( threads > 16 )); then threads=16; fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$threads}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$threads}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$threads}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"
export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-LAZY}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mode="${1:-preflight}"
case "$mode" in
  preflight|smoke|pilot|retry|report|preflight-convergence|smoke-convergence|convergence|retry-convergence|report-convergence|preflight-post|post-convergence|report-post|preflight-followup|followup|report-followup|preflight-completion|completion|report-completion) ;;
  *) echo "Mode: preflight|smoke|pilot|retry|report|preflight-convergence|smoke-convergence|convergence|retry-convergence|report-convergence|preflight-post|post-convergence|report-post|preflight-followup|followup|report-followup|preflight-completion|completion|report-completion"; exit 2;;
esac
mkdir -p outputs/remote_environment
exec 9>outputs/remote_environment/gpu0.lock
flock -n 9 || { echo "A Week9 job is already running in this release"; exit 1; }
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "Source changed since release freeze; build a new release before running"
    exit 1
fi

# The completion pipeline is a runtime-only composition of the two already
# frozen scientific profiles.  It deliberately leaves every job config, seed,
# batch size and model option untouched.
completion_profiles=(qwen7b-rift-diagnostics qwen7b-seed9102)
completion_outputs=(outputs/week9_7b_rift_diagnostics_v1 outputs/week9_7b_seed9102_v1)
workers_per_gpu="${WEEK9_WORKERS_PER_GPU:-2}"
if ! [[ "$workers_per_gpu" =~ ^[1-9][0-9]*$ ]]; then
    echo "WEEK9_WORKERS_PER_GPU must be a positive integer"
    exit 2
fi

run_completion_preflight() {
    local index profile output
    for index in "${!completion_profiles[@]}"; do
        profile="${completion_profiles[$index]}"
        output="${completion_outputs[$index]}"
        python scripts/run_week9_generation.py --profile "$profile" --gpu 0 --output-root "$output" --dry-run
        python scripts/run_week9_generation.py --profile "$profile" --gpu 0 --output-root "$output" --prepare-only
        python scripts/run_week9_generation.py --profile "$profile" --gpu 0 --output-root "$output" --plan-only
    done
    CUDA_VISIBLE_DEVICES="" python -m pytest \
        tests/test_week9_launcher.py tests/test_week9_generation.py \
        tests/test_week9_analysis.py tests/test_week9_7b_remote.py -q
    # Download once and exercise the production NF4/PEFT load before two workers
    # contend for the same Hugging Face cache.
    CUDA_VISIBLE_DEVICES=0 python scripts/cache_week9_7b_model.py
}

check_completion_gpu() {
    CUDA_VISIBLE_DEVICES=0 python -c 'import os, torch; workers=int(os.environ.get("WEEK9_WORKERS_PER_GPU", "2")); assert torch.cuda.is_available(); p=torch.cuda.get_device_properties(0); free,total=torch.cuda.mem_get_info(); reserve=(workers*12+4)*2**30; print({"gpu": p.name, "capability": f"{p.major}.{p.minor}", "free_GiB": free/2**30, "total_GiB": total/2**30, "workers": workers, "required_free_GiB": reserve/2**30}); assert (p.major,p.minor)>=(10,0), "This frozen Blackwell profile expects compute capability >= 10.0"; assert free>=reserve, "Not enough free VRAM for requested concurrent workers"'
}

run_completion_cohort() {
    local profile="$1" output="$2" status analysis_status curve_status analysis_target
    analysis_target="rift_core"
    # The diagnostic cohort intentionally contains only RIFT and RIFT-Diag;
    # the analyzer default (rift_core) is not declared in that matrix.
    if [[ "$profile" == "qwen7b-rift-diagnostics" ]]; then
        analysis_target="rift"
    fi
    local command=(python scripts/run_week9_generation.py --profile "$profile" --gpu 0 \
        --workers-per-gpu "$workers_per_gpu" --output-root "$output")
    set +e
    "${command[@]}"
    status=$?
    set -e
    if [[ "$status" != 0 && "$workers_per_gpu" -gt 1 ]]; then
        echo "Concurrent cohort failed with exit $status; retrying incomplete jobs with one worker on GPU0"
        set +e
        python scripts/run_week9_generation.py --profile "$profile" --gpu 0 \
            --workers-per-gpu 1 --output-root "$output" --retry-incomplete
        status=$?
        set -e
    fi
    set +e
    python scripts/analyze_week9_generation.py --input-dir "$output" --target "$analysis_target"
    analysis_status=$?
    python scripts/analyze_week9_learning_curve.py --input-dir "$output"
    curve_status=$?
    set -e
    if [[ "$status" != 0 ]]; then return "$status"; fi
    if [[ "$analysis_status" == 0 && "$curve_status" != 0 ]]; then analysis_status="$curve_status"; fi
    return "$analysis_status"
}

if [[ "$mode" == preflight-completion ]]; then
    run_completion_preflight
    exit 0
elif [[ "$mode" == report-completion ]]; then
    for index in "${!completion_profiles[@]}"; do
        python scripts/analyze_week9_generation.py --input-dir "${completion_outputs[$index]}"
        python scripts/analyze_week9_learning_curve.py --input-dir "${completion_outputs[$index]}"
        python scripts/diagnose_week9_rouge.py "${completion_outputs[$index]}" \
            --output "${completion_outputs[$index]}/rouge_diagnostics.json"
    done
    exit 0
elif [[ "$mode" == completion ]]; then
    busy="$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
    if [[ -n "$busy" ]]; then echo "GPU0 already has compute processes: $busy"; exit 1; fi
    export WEEK9_WORKERS_PER_GPU="$workers_per_gpu"
    check_completion_gpu
    for index in "${!completion_profiles[@]}"; do
        run_completion_cohort "${completion_profiles[$index]}" "${completion_outputs[$index]}"
    done
    exit 0
fi

profile=qwen7b-pilot
output=outputs/week9_7b_pilot_v1
operation="$mode"
case "$mode" in
  preflight-convergence) profile=qwen7b-convergence; output=outputs/week9_7b_convergence_v1; operation=preflight ;;
  smoke-convergence) profile=qwen7b-convergence; output=outputs/week9_7b_convergence_smoke_v1; operation=smoke ;;
  convergence) profile=qwen7b-convergence; output=outputs/week9_7b_convergence_v1; operation=pilot ;;
  retry-convergence) profile=qwen7b-convergence; output=outputs/week9_7b_convergence_v1; operation=retry ;;
  report-convergence) profile=qwen7b-convergence; output=outputs/week9_7b_convergence_v1; operation=report ;;
  preflight-post) profile=qwen7b-rift-diagnostics; output=outputs/week9_7b_rift_diagnostics_v1; operation=preflight ;;
  post-convergence) profile=qwen7b-rift-diagnostics; output=outputs/week9_7b_rift_diagnostics_v1; operation=pilot ;;
  report-post) profile=qwen7b-rift-diagnostics; output=outputs/week9_7b_rift_diagnostics_v1; operation=report ;;
  preflight-followup) profile=qwen7b-seed9102; output=outputs/week9_7b_seed9102_v1; operation=preflight ;;
  followup) profile=qwen7b-seed9102; output=outputs/week9_7b_seed9102_v1; operation=pilot ;;
  report-followup) profile=qwen7b-seed9102; output=outputs/week9_7b_seed9102_v1; operation=report ;;
  smoke) output=outputs/week9_7b_smoke_v1 ;;
esac
command=(python scripts/run_week9_generation.py --profile "$profile" --gpu 0 --output-root "$output")
if [[ "$operation" == preflight ]]; then
    "${command[@]}" --dry-run
    "${command[@]}" --prepare-only
    "${command[@]}" --plan-only
    CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_week9_launcher.py tests/test_week9_generation.py tests/test_week9_analysis.py tests/test_week9_7b_remote.py -q
elif [[ "$operation" == report ]]; then
    python scripts/analyze_week9_generation.py --input-dir "$output"
    if [[ "$profile" == qwen7b-convergence ]]; then
        python scripts/analyze_week9_learning_curve.py --input-dir "$output"
    fi
    python scripts/diagnose_week9_rouge.py "$output" --output "$output/rouge_diagnostics.json"
else
    # Refuse to compete with an already active compute process, including another checkout.
    busy="$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
    if [[ -n "$busy" ]]; then echo "GPU0 already has compute processes: $busy"; exit 1; fi
    CUDA_VISIBLE_DEVICES=0 python -c 'import torch; assert torch.cuda.is_available(); p=torch.cuda.get_device_properties(0); free,total=torch.cuda.mem_get_info(); print({"gpu": p.name, "capability": f"{p.major}.{p.minor}", "free_GiB": free/2**30, "total_GiB": total/2**30}); assert (p.major, p.minor) >= (10, 0), "This frozen Blackwell profile expects compute capability >= 10.0"; assert free >= 28*2**30, "Need at least 28 GiB free before starting the optimized 7B run"'
    if [[ "$operation" == smoke ]]; then command+=(--smoke); fi
    if [[ "$operation" == retry ]]; then command+=(--retry-incomplete); fi
    # Analyze completed jobs even if a later worker fails. Keep the original failure status.
    set +e
    "${command[@]}"
    status=$?
    python scripts/analyze_week9_generation.py --input-dir "$output"
    analysis_status=$?
    set -e
    printf '%s\n' "$status" > outputs/remote_environment/last_worker_exit.txt
    if [[ "$status" != 0 ]]; then exit "$status"; fi
    exit "$analysis_status"
fi
