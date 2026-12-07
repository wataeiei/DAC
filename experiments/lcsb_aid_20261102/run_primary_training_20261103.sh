#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${DAC_PYTHON:-python}"
TRAIN="$ROOT/experiments/lcsb_aid_20261102/train_lcsb.py"
OUT="$ROOT/outputs/lcsb_aid_20261102"
LOGS="$OUT/logs"
mkdir -p "$LOGS"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

for seed in 42 43 44; do
  target="$OUT/r50_seed${seed}"
  if [[ -f "$target/lora_adapter.pt" ]]; then
    echo "seed ${seed}: existing adapter reused"
    continue
  fi
  "$PY" "$TRAIN" \
    --model_id acceptee/DiT4SR \
    --base_model_id stabilityai/stable-diffusion-3.5-medium \
    --variant dit4sr_q --image_size 256 --sr_scale 4 --dtype bf16 \
    --target qv --rank 8 --alpha 16 --local_files_only \
    --loss_mode official_flow --data_dir data/aid2520/train_hr \
    --output_dir "outputs/lcsb_aid_20261102/r50_seed${seed}" \
    --max_images 0 --lora_selection all --batch_size 1 --num_workers 0 \
    --train_steps 1000 --disable_profiling \
    --train_noise_ratios 0.05 0.2 0.4 0.6 0.8 0.95 \
    --lr 1e-5 --grad_clip 1 --seed "$seed" --profile_seed 2026 \
    --checkpoint_every 250 --log_every 10 --lcsb_ratio 0.5 \
    --lcsb_warmup 50 --lcsb_selection_seed "$((seed + 1000))" \
    --execute_training > "$LOGS/r50_seed${seed}.log" 2>&1
  echo "seed ${seed}: training completed"
done

echo "All primary LCSB training runs completed."
