#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${DAC_PYTHON:-python}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
STEPS="${STEPS:-20}"
EVAL_BATCHES="${EVAL_BATCHES:-20}"
OUT="outputs/dac_single_block_bypass_audit"
cd "$ROOT"

selected=(0 1 5 12 13 14 15 17)
eligible=()
for index in $(seq 0 23); do
  keep=1
  for chosen in "${selected[@]}"; do
    [[ "$index" == "$chosen" ]] && keep=0
  done
  [[ "$keep" == 1 ]] && eligible+=("$index")
done

common=(
  --model_id acceptee/DiT4SR --base_model_id stabilityai/stable-diffusion-3.5-medium
  --variant dit4sr_q --loss_mode official_flow
  --data_dir data/ucmerced/train_hr --image_size 256 --max_images 0 --sr_scale 4
  --dtype bf16 --target qv --rank 8 --alpha 16 --batch_size 1 --num_workers 0
  --train_steps "$STEPS" --disable_profiling
  --train_noise_ratios 0.05 0.2 0.4 0.6 0.8 0.95
  --lr 1e-5 --grad_clip 1.0 --seed 42 --profile_seed 2026
  --reset_seed_after_lora_injection --checkpoint_every 0 --log_every 10
  --local_files_only --residual_execution single_pass
  --lora_selection metadata --lora_block_budget 8
  --lora_selection_file outputs/dit4sr_fixed_ucm_k8_policy/selection.json
)

run_one() {
  local label="$1" block="${2:-}"
  local directory="$OUT/train_${label}"
  if [[ -s "$directory/lora_adapter.pt" ]] && [[ "$(tail -n1 "$directory/train_log.csv" | cut -d, -f1)" == "$STEPS" ]]; then
    return
  fi
  extra=(--controller_b0)
  [[ -n "$block" ]] && extra=(--fixed_skip_blocks "transformer_blocks.${block}")
  "$PY" train_hf_dit4sr_all_lora_importance.py --output_dir "$directory" \
    "${common[@]}" "${extra[@]}"
}

run_one b0
for index in "${eligible[@]}"; do
  run_one "block${index}" "$index"
done

adapters=(--adapter "B0=$OUT/train_b0/lora_adapter.pt")
for index in "${eligible[@]}"; do
  adapters+=(--adapter "Block${index}=$OUT/train_block${index}/lora_adapter.pt")
done

if [[ ! -s "$OUT/validation/official_flow_validation.csv" ]]; then
  "$PY" eval_hf_dit4sr_lora_loss.py \
    --model_id acceptee/DiT4SR --base_model_id stabilityai/stable-diffusion-3.5-medium \
    --variant dit4sr_q --data_dir data/ucmerced/val_hr --output_dir "$OUT/validation" \
    --image_size 256 --max_images 0 --eval_batches "$EVAL_BATCHES" \
    --noise_ratios 0.05 0.2 0.4 0.6 0.8 0.95 --eval_seed 4242 \
    --target qv --rank 8 --alpha 16 --dtype bf16 --sr_scale 4 \
    --allow_sparse_adapter --exclude_image val_0418.png --local_files_only \
    "${adapters[@]}"
fi

"$PY" summarize_dac_single_block_bypass_audit.py \
  --root "$OUT" \
  --importance_csv outputs/dit4sr_q_ucm_all_lora_1000_seed42/lora_importance_evolution.csv \
  --output_dir paper_results/dac_single_block_bypass_audit
