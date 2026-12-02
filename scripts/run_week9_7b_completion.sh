#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p outputs/remote_environment

run_phase() {
    local name="$1"
    shift
    local log="outputs/remote_environment/${name}.log"
    local marker="outputs/remote_environment/${name}.exit"
    if [[ -f "$marker" && "$(tr -d '[:space:]' < "$marker")" == 0 ]]; then
        echo "[$(date --iso-8601=seconds)] $name already completed; skipping"
        return 0
    fi
    echo "[$(date --iso-8601=seconds)] starting $name"
    set +e
    "$@" >>"$log" 2>&1
    local status=$?
    set -e
    printf '%s\n' "$status" >"$marker"
    echo "[$(date --iso-8601=seconds)] $name exit=$status"
    return "$status"
}

# These calls are deliberately blocking.  The next phase cannot start merely
# because a tmux session was created; it starts only after the prior exit marker
# was written with code zero.
run_phase bootstrap bash scripts/bootstrap_week9_remote.sh
run_phase preflight-completion bash scripts/run_week9_7b_remote.sh preflight-completion
run_phase completion bash scripts/run_week9_7b_remote.sh completion

echo "[$(date --iso-8601=seconds)] all eight Week 9 7B completion jobs finished"
