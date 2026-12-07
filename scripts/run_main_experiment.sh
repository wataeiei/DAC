#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/paths.yaml}"
PYTHON="${DAC_PYTHON:-python}"
"$PYTHON" scripts/reproduce.py check --config "$CONFIG" --datasets ucm aid nwpu --mode formal
"$PYTHON" scripts/reproduce.py formal --config "$CONFIG" --stages train sr iqa semantic
