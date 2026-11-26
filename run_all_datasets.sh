#!/usr/bin/env bash

# Run all configured datasets sequentially. Each dataset is evaluated
# immediately after its inference finishes successfully.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASETS=(hotpotqa 2wiki iirc strategyqa)
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/run_logs}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"

mkdir -p "$LOG_DIR"

on_error() {
    local exit_code=$?
    echo "[$(date '+%F %T')] FAILED (exit=$exit_code, line=${BASH_LINENO[0]}): ${BASH_COMMAND}" >&2
    exit "$exit_code"
}
trap on_error ERR

command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
    echo "Python executable not found: $PYTHON_BIN" >&2
    exit 127
}

echo "[$(date '+%F %T')] Starting all datasets"
echo "Project: $SCRIPT_DIR"
echo "Python:  $PYTHON_BIN"

for dataset in "${DATASETS[@]}"; do
    config="$SCRIPT_DIR/config/llama2-7b-chat-hf/$dataset/config.json"
    log_file="$LOG_DIR/${RUN_STAMP}_${dataset}.log"

    if [[ ! -f "$config" ]]; then
        echo "Config not found: $config" >&2
        exit 1
    fi

    # main.py chooses the first unused numeric child of output_dir.
    # Calculate the same path before inference so only this run is evaluated.
    run_dir="$($PYTHON_BIN - "$config" <<'PY'
import json
import os
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    output_root = os.path.abspath(os.path.expanduser(json.load(f)["output_dir"]))

existing = set(os.listdir(output_root)) if os.path.isdir(output_root) else set()
for index in range(10000):
    if str(index) not in existing:
        print(os.path.join(output_root, str(index)))
        break
else:
    raise RuntimeError(f"No free numeric result directory under {output_root}")
PY
)"

    echo "[$(date '+%F %T')] [$dataset] inference -> $run_dir" | tee -a "$log_file"
    "$PYTHON_BIN" main.py -c "$dataset" 2>&1 | tee -a "$log_file"

    if [[ ! -s "$run_dir/output.txt" || ! -f "$run_dir/config.json" ]]; then
        echo "Inference output is missing or empty: $run_dir/output.txt" | tee -a "$log_file" >&2
        exit 1
    fi

    echo "[$(date '+%F %T')] [$dataset] evaluation" | tee -a "$log_file"
    "$PYTHON_BIN" evaluate_.py --dir "$run_dir" 2>&1 | tee -a "$log_file"

    if [[ ! -s "$run_dir/result.tsv" ]]; then
        echo "Evaluation result is missing or empty: $run_dir/result.tsv" | tee -a "$log_file" >&2
        exit 1
    fi

    echo "[$(date '+%F %T')] [$dataset] completed" | tee -a "$log_file"
    sed 's/^/  /' "$run_dir/result.tsv" | tee -a "$log_file"
done

echo "[$(date '+%F %T')] All datasets completed successfully"
echo "Logs: $LOG_DIR"
