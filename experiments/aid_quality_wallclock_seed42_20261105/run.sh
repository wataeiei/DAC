#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAR="${DAC_PYTHON:-python}"
IQA="${DAC_IQA_PYTHON:-$STAR}"
EVAL=outputs/aid_quality_wallclock_seed42_20261105
PAPER=paper_results/aid_quality_wallclock_seed42_20261105

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd "$ROOT"
mkdir -p "$EVAL" "$PAPER/iqa" "$PAPER/semantic"

echo "[$(date -Is)] SR evaluation started"
NAMES=(All-LoRA-250 All-LoRA-500 Ours-250 Ours-500 Ours-750)
ADAPTERS=(
  outputs/dit4sr_aid_all_lora_wallclock650_20261105/seed42/lora_adapter_step_00250.pt
  outputs/dit4sr_aid_all_lora_wallclock650_20261105/seed42/lora_adapter_step_00500.pt
  outputs/dit4sr_aid_final_singlepass_train_20261101/seed42/lora_adapter_step_00250.pt
  outputs/dit4sr_aid_final_singlepass_train_20261101/seed42/lora_adapter_step_00500.pt
  outputs/dit4sr_aid_final_singlepass_train_20261101/seed42/lora_adapter_step_00750.pt
)
for i in "${!NAMES[@]}"; do
  NAME=${NAMES[$i]}
  ADAPTER=${ADAPTERS[$i]}
  mkdir -p "$EVAL/$NAME"
  if [[ -s "$EVAL/$NAME/sr_metrics_summary.csv" ]]; then
    echo "[$(date -Is)] ${NAME}: existing complete SR summary found; skipping"
    continue
  fi
  echo "[$(date -Is)] ${NAME}: SR evaluation started"
  "$STAR" eval_hf_dit4sr_sr_metrics.py \
    --model_id acceptee/DiT4SR \
    --base_model_id stabilityai/stable-diffusion-3.5-medium \
    --variant dit4sr_q --image_size 256 --sr_scale 4 --dtype bf16 \
    --target qv --rank 8 --alpha 16 --local_files_only \
    --data_dir data/aid2520/val_hr \
    --train_dir_for_overlap_check data/aid2520/train_hr \
    --output_dir "$EVAL/$NAME" \
    --adapter "$NAME=$ADAPTER" \
    --merge_lora_for_eval --allow_sparse_adapter --skip_baselines --max_images 420 \
    --num_inference_steps 20 --eval_seed 4242 --warmup_images 1 \
    --crop_border 4 --color_fix adain \
    2>&1 | tee "$EVAL/$NAME/sr_eval.log"
done

echo "[$(date -Is)] IQA evaluation started"
"$IQA" eval_sr_iqa.py \
  --eval_manifest data/aid2520/val_eval_manifest.csv \
  --hr_dir data/aid2520/val_hr \
  --source "All-LoRA-250=$EVAL/All-LoRA-250/images/All-LoRA-250" \
  --source "All-LoRA-500=$EVAL/All-LoRA-500/images/All-LoRA-500" \
  --source "Ours-250=$EVAL/Ours-250/images/Ours-250" \
  --source "Ours-500=$EVAL/Ours-500/images/Ours-500" \
  --source "Ours-750=$EVAL/Ours-750/images/Ours-750" \
  --output_dir "$PAPER/iqa" \
  --metrics lpips musiq maniqa clipiqa liqe \
  --reference_size 256 --device cuda --batch_size 1 \
  2>&1 | tee "$PAPER/iqa_eval.log"

echo "[$(date -Is)] semantic evaluation started"
"$STAR" ucmerced_semantic_classifier.py eval \
  --checkpoint outputs/aid2520_resnet18_classifier/best_classifier.pt \
  --eval_manifest data/aid2520/val_eval_manifest.csv \
  --source "All-LoRA-250=$EVAL/All-LoRA-250/images/All-LoRA-250" \
  --source "All-LoRA-500=$EVAL/All-LoRA-500/images/All-LoRA-500" \
  --source "Ours-250=$EVAL/Ours-250/images/Ours-250" \
  --source "Ours-500=$EVAL/Ours-500/images/Ours-500" \
  --source "Ours-750=$EVAL/Ours-750/images/Ours-750" \
  --output_dir "$PAPER/semantic" \
  --batch_size 64 --image_size 224 --dtype bf16 --num_workers 2 --seed 2026 \
  2>&1 | tee "$PAPER/semantic_eval.log"

echo "[$(date -Is)] quality-wall-clock checkpoint evaluation complete"
