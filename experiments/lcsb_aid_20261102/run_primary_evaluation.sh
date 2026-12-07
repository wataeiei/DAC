#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAR="${DAC_PYTHON:-python}"
IQA="${DAC_IQA_PYTHON:-$STAR}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd "$ROOT"

mkdir -p outputs/lcsb_aid_eval420_20261102/logs

for SEED in 42 43 44; do
  NAME="LCSB-r50_seed${SEED}"
  EVAL_DIR="outputs/lcsb_aid_eval420_20261102/r50_seed${SEED}"
  PAPER_DIR="paper_results/lcsb_aid_20261102/r50_seed${SEED}"

  echo "[$(date -Is)] seed ${SEED}: SR evaluation started"
  "$STAR" eval_hf_dit4sr_sr_metrics.py \
    --model_id acceptee/DiT4SR \
    --base_model_id stabilityai/stable-diffusion-3.5-medium \
    --variant dit4sr_q --image_size 256 --sr_scale 4 --dtype bf16 \
    --target qv --rank 8 --alpha 16 --local_files_only \
    --data_dir data/aid2520/val_hr \
    --train_dir_for_overlap_check data/aid2520/train_hr \
    --output_dir "$EVAL_DIR" \
    --adapter "$NAME=outputs/lcsb_aid_20261102/r50_seed${SEED}/lora_adapter.pt" \
    --merge_lora_for_eval --skip_baselines --max_images 420 \
    --num_inference_steps 20 --eval_seed 4242 --warmup_images 1 \
    --crop_border 4 --color_fix adain \
    2>&1 | tee "outputs/lcsb_aid_eval420_20261102/logs/sr_seed${SEED}.log"

  echo "[$(date -Is)] seed ${SEED}: IQA evaluation started"
  "$IQA" eval_sr_iqa.py \
    --eval_manifest data/aid2520/val_eval_manifest.csv \
    --hr_dir data/aid2520/val_hr \
    --source "$NAME=$EVAL_DIR/images/$NAME" \
    --output_dir "$PAPER_DIR/iqa" \
    --metrics lpips musiq maniqa clipiqa liqe \
    --reference_size 256 --device cuda --batch_size 1 \
    2>&1 | tee "outputs/lcsb_aid_eval420_20261102/logs/iqa_seed${SEED}.log"

  echo "[$(date -Is)] seed ${SEED}: semantic evaluation started"
  "$STAR" ucmerced_semantic_classifier.py eval \
    --checkpoint outputs/aid2520_resnet18_classifier/best_classifier.pt \
    --eval_manifest data/aid2520/val_eval_manifest.csv \
    --source "$NAME=$EVAL_DIR/images/$NAME" \
    --output_dir "$PAPER_DIR/semantic" \
    --batch_size 64 --image_size 224 --dtype bf16 --num_workers 2 --seed 2026 \
    2>&1 | tee "outputs/lcsb_aid_eval420_20261102/logs/semantic_seed${SEED}.log"

  echo "[$(date -Is)] seed ${SEED}: complete"
done

echo "[$(date -Is)] all primary LCSB evaluations complete"
