#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="${DAC_PYTHON:-python}"
IQA_PYTHON_BIN="${DAC_IQA_PYTHON:-$PYTHON_BIN}"
RUNNER="$ROOT_DIR/run_infdit_lora_experiment.py"
OUTPUT_DIR="$ROOT_DIR/outputs/infdit_ucm"

export INFDIT_OPENCLIP_FROM_CHECKPOINT=1
export WANDB_MODE=disabled

COMMON=(
    --output-dir "$OUTPUT_DIR"
    --seed 42
    --image-size 256
    --scale 4
    --rank 8
    --alpha 16
    --num-sampling-steps 20
    --batch-size 8
)

"$PYTHON_BIN" "$RUNNER" --action generate --method base "${COMMON[@]}"
"$PYTHON_BIN" "$RUNNER" --action generate --method all "${COMMON[@]}" \
    --adapter "$OUTPUT_DIR/all/adapter.pt"
"$PYTHON_BIN" "$RUNNER" --action generate --method ours "${COMMON[@]}" \
    --adapter "$OUTPUT_DIR/ours/adapter.pt"

"$IQA_PYTHON_BIN" "$ROOT_DIR/eval_sr_iqa.py" \
    --eval_manifest "$ROOT_DIR/data/ucmerced/val_eval_manifest.csv" \
    --hr_dir "$ROOT_DIR/data/ucmerced/val_hr" \
    --source "Base=$OUTPUT_DIR/base/images" \
    --source "All-LoRA=$OUTPUT_DIR/all/images" \
    --source "Ours=$OUTPUT_DIR/ours/images" \
    --output_dir "$OUTPUT_DIR/evaluation" \
    --metrics psnr ssim lpips clipiqa \
    --device cuda --resume

"$PYTHON_BIN" "$ROOT_DIR/ucmerced_semantic_classifier.py" eval \
    --checkpoint "$ROOT_DIR/outputs/ucmerced_resnet18_classifier/best_classifier.pt" \
    --eval_manifest "$ROOT_DIR/data/ucmerced/val_eval_manifest.csv" \
    --source "Base=$OUTPUT_DIR/base/images" \
    --source "All-LoRA=$OUTPUT_DIR/all/images" \
    --source "Ours=$OUTPUT_DIR/ours/images" \
    --output_dir "$OUTPUT_DIR/semantic_evaluation"
