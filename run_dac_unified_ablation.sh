#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${DAC_PYTHON:-python}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
STEPS="${STEPS:-1000}"
SEEDS="${SEEDS:-42 43 44}"
METHODS="${METHODS:-all_lora uniform_top8 grad_top8 controller_b0 static_b8 dynamic_b8 global_tau ours}"
TAG="${TAG:-full1000}"
cd "$ROOT"

common=(
  --model_id acceptee/DiT4SR
  --base_model_id stabilityai/stable-diffusion-3.5-medium
  --variant dit4sr_q
  --loss_mode official_flow
  --data_dir data/ucmerced/train_hr
  --image_size 256
  --max_images 0
  --sr_scale 4
  --dtype bf16
  --target qv
  --rank 8
  --alpha 16
  --batch_size 1
  --num_workers 0
  --train_steps "$STEPS"
  --disable_profiling
  --train_noise_ratios 0.05 0.2 0.4 0.6 0.8 0.95
  --lr 1e-5
  --grad_clip 1.0
  --profile_seed 2026
  --reset_seed_after_lora_injection
  --checkpoint_every 0
  --log_every 10
  --local_files_only
  --residual_execution single_pass
)

is_complete() {
  local out="$1"
  [[ -s "$out/summary.csv" && -s "$out/train_log.csv" && -s "$out/lora_adapter.pt" ]] || return 1
  [[ "$(tail -n 1 "$out/train_log.csv" | cut -d, -f1)" == "$STEPS" ]]
}

run_one() {
  local method="$1" seed="$2"
  local out="outputs/dac_unified_ablation/${TAG}/${method}_seed${seed}"
  if is_complete "$out"; then
    echo "[skip] method=$method seed=$seed"
    return
  fi
  mkdir -p "$out"
  local extra=()
  case "$method" in
    all_lora)
      extra=(--lora_selection all)
      ;;
    uniform_top8)
      extra=(--lora_selection uniform --lora_block_budget 8)
      ;;
    grad_top8)
      extra=(
        --lora_selection metadata --lora_block_budget 8
        --lora_selection_file outputs/dit4sr_fixed_ucm_k8_policy/selection.json
      )
      ;;
    controller_b0)
      extra=(
        --lora_selection metadata --lora_block_budget 8
        --lora_selection_file outputs/dit4sr_fixed_ucm_k8_policy/selection.json
        --controller_b0
      )
      ;;
    static_b8)
      extra=(
        --lora_selection metadata --lora_block_budget 8
        --lora_selection_file outputs/dit4sr_fixed_ucm_k8_policy/selection.json
        --fixed_skip_blocks
          transformer_blocks.2 transformer_blocks.4 transformer_blocks.6
          transformer_blocks.9 transformer_blocks.20 transformer_blocks.21
          transformer_blocks.22 transformer_blocks.23
      )
      ;;
    dynamic_b8)
      extra=(
        --lora_selection metadata --lora_block_budget 8
        --lora_selection_file outputs/dit4sr_fixed_ucm_k8_policy/selection.json
        --blockskip_importance_csv outputs/dit4sr_q_ucm_all_lora_1000_seed42/lora_importance_evolution.csv
        --blockskip_importance_step 0 --protect_selected_lora_blocks
        --blockskip_protected_blocks transformer_blocks.18
        --blockskip_schedule 0.05:8 0.2:8 0.4:8 0.6:8 0.8:8 0.95:8
        --blockskip_min_run 1 --blockskip_max_run 24 --blockskip_max_runs 24
      )
      ;;
    global_tau)
      # One raw normalized-gradient threshold tau=8.6329831e-5 yields
      # condition counts {1,0,0,3,10,6}, matching Ours' mean budget (3.33).
      extra=(
        --lora_selection metadata --lora_block_budget 8
        --lora_selection_file outputs/dit4sr_fixed_ucm_k8_policy/selection.json
        --blockskip_importance_csv outputs/dit4sr_q_ucm_all_lora_1000_seed42/lora_importance_evolution.csv
        --blockskip_importance_step 0 --protect_selected_lora_blocks
        --blockskip_schedule 0.05:1 0.2:0 0.4:0 0.6:3 0.8:10 0.95:6
        --blockskip_min_run 1 --blockskip_max_run 24 --blockskip_max_runs 24
      )
      ;;
    ours)
      extra=(
        --lora_selection metadata --lora_block_budget 8
        --lora_selection_file outputs/dit4sr_fixed_ucm_k8_policy/selection.json
        --blockskip_importance_csv outputs/dit4sr_q_ucm_all_lora_1000_seed42/lora_importance_evolution.csv
        --blockskip_importance_step 0 --protect_selected_lora_blocks
        --blockskip_schedule 0.05:2 0.2:2 0.4:2 0.6:2 0.8:8 0.95:4
        --blockskip_min_run 2 --blockskip_max_run 4 --blockskip_max_runs 3
      )
      ;;
    *)
      echo "unknown method: $method" >&2
      return 2
      ;;
  esac
  echo "[start] method=$method seed=$seed steps=$STEPS"
  "$PY" train_hf_dit4sr_all_lora_importance.py \
    --output_dir "$out" --seed "$seed" "${common[@]}" "${extra[@]}"
  is_complete "$out"
  echo "[done] method=$method seed=$seed"
}

# Interleave methods within each seed so slow thermal drift is not confounded
# with one method occupying a single contiguous time window.
for seed in $SEEDS; do
  for method in $METHODS; do
    run_one "$method" "$seed"
  done
done

echo "All requested unified ablation runs completed."
