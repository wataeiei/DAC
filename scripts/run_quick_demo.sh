#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/paths.yaml}"
PYTHON="${DAC_PYTHON:-python}"
"$PYTHON" scripts/reproduce.py check --config "$CONFIG" --datasets ucm --mode quick
"$PYTHON" scripts/reproduce.py quick --config "$CONFIG" --datasets ucm
