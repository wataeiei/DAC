#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="${DAC_PYTHON:-python}"
OUT=outputs/noise_gradient_mechanism_20261105
exec 9>"$OUT/queue.lock"
flock -n 9 || exit 1
"$PY" -u experiments/noise_gradient_mechanism_20261105/run_audit.py --domain aid --minimal > "$OUT/aid_final_minimal.log" 2>&1
"$PY" experiments/noise_gradient_mechanism_20261105/summarize.py --domain aid --minimal
