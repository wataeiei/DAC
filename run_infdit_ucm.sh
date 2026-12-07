#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="${DAC_PYTHON:-python}"
IQA_PYTHON_BIN="${DAC_IQA_PYTHON:-$PYTHON_BIN}"
RUNNER="$ROOT_DIR/run_infdit_lora_experiment.py"
OUTPUT_DIR="$ROOT_DIR/outputs/infdit_ucm"
MODE="${1:-smoke}"

export INFDIT_OPENCLIP_FROM_CHECKPOINT=1
export WANDB_MODE=disabled

if [[ "$MODE" == "smoke" ]]; then
    TRAIN_STEPS=2
    SAMPLE_STEPS=2
    MAX_IMAGES=1
    SAMPLE_BATCH=1
elif [[ "$MODE" == "full" ]]; then
    TRAIN_STEPS=1000
    SAMPLE_STEPS=20
    MAX_IMAGES=0
    SAMPLE_BATCH=8
else
    echo "Usage: $0 [smoke|full]" >&2
    exit 2
fi

COMMON=(
    --output-dir "$OUTPUT_DIR"
    --seed 42
    --image-size 256
    --scale 4
    --rank 8
    --alpha 16
)

"$PYTHON_BIN" "$RUNNER" --action generate --method base \
    "${COMMON[@]}" --num-sampling-steps "$SAMPLE_STEPS" --max-images "$MAX_IMAGES" --batch-size "$SAMPLE_BATCH"

"$PYTHON_BIN" "$RUNNER" --action profile \
    "${COMMON[@]}" --top-k 8 --profile-images-per-anchor 1

"$PYTHON_BIN" "$RUNNER" --action train --method all \
    "${COMMON[@]}" --steps "$TRAIN_STEPS" --lr 1e-5
"$PYTHON_BIN" "$RUNNER" --action train --method ours \
    "${COMMON[@]}" --steps "$TRAIN_STEPS" --lr 1e-5

for METHOD in all ours; do
    "$PYTHON_BIN" "$RUNNER" --action generate --method "$METHOD" \
        "${COMMON[@]}" --adapter "$OUTPUT_DIR/$METHOD/adapter.pt" \
        --num-sampling-steps "$SAMPLE_STEPS" --max-images "$MAX_IMAGES" --batch-size "$SAMPLE_BATCH"
done

IQA_MAX=()
if [[ "$MAX_IMAGES" -gt 0 ]]; then
    IQA_MAX=(--max_images "$MAX_IMAGES")
fi
"$IQA_PYTHON_BIN" "$ROOT_DIR/eval_sr_iqa.py" \
    --eval_manifest "$ROOT_DIR/data/ucmerced/val_eval_manifest.csv" \
    --hr_dir "$ROOT_DIR/data/ucmerced/val_hr" \
    --source "Base=$OUTPUT_DIR/base/images" \
    --source "All-LoRA=$OUTPUT_DIR/all/images" \
    --source "Ours=$OUTPUT_DIR/ours/images" \
    --output_dir "$OUTPUT_DIR/evaluation" \
    --metrics psnr ssim lpips clipiqa \
    --device cuda "${IQA_MAX[@]}"

if [[ "$MODE" == "full" ]]; then
    "$PYTHON_BIN" "$ROOT_DIR/ucmerced_semantic_classifier.py" eval \
        --checkpoint "$ROOT_DIR/outputs/ucmerced_resnet18_classifier/best_classifier.pt" \
        --eval_manifest "$ROOT_DIR/data/ucmerced/val_eval_manifest.csv" \
        --source "Base=$OUTPUT_DIR/base/images" \
        --source "All-LoRA=$OUTPUT_DIR/all/images" \
        --source "Ours=$OUTPUT_DIR/ours/images" \
        --output_dir "$OUTPUT_DIR/semantic_evaluation"
fi
