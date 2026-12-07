#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${TSD_SR_ROOT:?Set TSD_SR_ROOT to the official TSD-SR checkout}"
: "${SD3_MODEL:?Set SD3_MODEL to the Stable Diffusion 3 checkpoint}"
TSD="$TSD_SR_ROOT"
STAR="${DAC_PYTHON:-python}"
IQA="${DAC_IQA_PYTHON:-$STAR}"
TSDPY="${TSD_SR_PYTHON:-python}"
TSDLIB="${TSD_SR_LIB:-}"
EXP="$ROOT/experiments/tsdsr_infdit_final_multiseed_20261106"
OUT="$ROOT/outputs/tsdsr_infdit_final_multiseed_20261106"
LOG="$OUT/logs"
mkdir -p "$LOG"
mkdir -p "$OUT/triton_cache"
export INFDIT_OPENCLIP_FROM_CHECKPOINT=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR="$OUT/triton_cache"
export PYTHONPATH="$TSD${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

run_logged() {
  local name="$1"; shift
  printf '%s START %s\n' "$(date -Is)" "$name" | tee -a "$LOG/stages.log"
  "$@" 2>&1 | tee "$LOG/${name}.log"
  printf '%s DONE  %s\n' "$(date -Is)" "$name" | tee -a "$LOG/stages.log"
}

TSD_SEL="$EXP/tsdsr_aid_policy/selection.json"
TSD_POL="$EXP/tsdsr_aid_policy/bypass_policy_by_noise.csv"
INF_SEL="$EXP/infdit_ucm_policy/selection.json"
INF_POL="$EXP/infdit_ucm_policy/bypass_policy_by_noise.csv"

for seed in 42 43 44; do
  for method in all ours; do
    dest="$OUT/tsdsr_aid/${method}_seed${seed}"
    if [[ -f "$dest/transformer.safetensors" && -f "$dest/metadata.json" ]]; then
      echo "SKIP existing tsdsr_${method}_seed${seed}" | tee -a "$LOG/stages.log"
      continue
    fi
    args=(
      env LD_LIBRARY_PATH="${TSDLIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      "$TSDPY" "$ROOT/train_tsdsr_lora.py"
      --pretrained_model "$SD3_MODEL"
      --official_lora_dir "$TSD/checkpoint/tsdsr-mse"
      --teacher_lora_dir "$TSD/checkpoint/teacher"
      --default_embedding_dir "$TSD/dataset/default"
      --null_embedding_dir "$TSD/dataset/null"
      --data_dir "$ROOT/data/aid2520/train_hr"
      --output_dir "$dest" --method "${method}-final-v1.3"
      --train_steps 1000 --timing_warmup_steps 10 --checkpoint_every 0
      --batch_size 1 --num_workers 0 --lr 1e-5 --reg_lr 1e-6
      --rank 8 --alpha 16 --reg_rank 16 --dtype fp16 --seed "$seed"
    )
    if [[ "$method" == ours ]]; then
      args+=(--selection metadata --selection_file "$TSD_SEL" --bypass_policy_csv "$TSD_POL")
    else
      args+=(--selection all)
    fi
    run_logged "tsdsr_${method}_seed${seed}" "${args[@]}"
  done
done

TSD_EVAL="$OUT/tsdsr_aid/evaluation"
if [[ ! -f "$TSD_EVAL/sr_metrics_summary.csv" ]]; then
  adapters=()
  for seed in 42 43 44; do
    adapters+=(--adapter "All-LoRA-S${seed}=$OUT/tsdsr_aid/all_seed${seed}/transformer.safetensors")
    adapters+=(--adapter "Ours-S${seed}=$OUT/tsdsr_aid/ours_seed${seed}/transformer.safetensors")
  done
  run_logged tsdsr_generate \
    env LD_LIBRARY_PATH="${TSDLIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$TSDPY" "$ROOT/eval_tsdsr_lora_sr_metrics.py" \
    --pretrained_model "$SD3_MODEL" \
    --official_lora_dir "$TSD/checkpoint/tsdsr-mse" \
    --embedding_dir "$TSD/dataset/default" \
    --data_dir "$ROOT/data/aid2520/val_hr" \
    --lq_dir "$TSD/outputs/aid-base-val420/input" \
    --eval_manifest "$ROOT/data/aid2520/val_eval_manifest.csv" \
    --train_dir_for_overlap_check "$ROOT/data/aid2520/train_hr" \
    --output_dir "$TSD_EVAL" --skip_base_eval \
    --image_size 256 --sr_scale 4 --rank 8 --alpha 16 \
    --eval_seed 4242 --crop_border 4 --color_fix adain --dtype fp16 \
    "${adapters[@]}"
fi

sources=()
for seed in 42 43 44; do
  sources+=(--source "All-LoRA-S${seed}=$TSD_EVAL/images/All-LoRA-S${seed}")
  sources+=(--source "Ours-S${seed}=$TSD_EVAL/images/Ours-S${seed}")
done
if [[ ! -f "$TSD_EVAL/iqa/iqa_metrics_summary.csv" ]]; then
  run_logged tsdsr_iqa "$IQA" "$ROOT/eval_sr_iqa.py" \
    --eval_manifest "$ROOT/data/aid2520/val_eval_manifest.csv" \
    --hr_dir "$ROOT/data/aid2520/val_hr" "${sources[@]}" \
    --output_dir "$TSD_EVAL/iqa" \
    --reference_size 256 \
    --metrics lpips musiq maniqa clipiqa liqe --device cuda --batch_size 8
fi
if [[ ! -f "$TSD_EVAL/semantic/semantic_metrics_summary.csv" ]]; then
  run_logged tsdsr_semantic "$STAR" "$ROOT/ucmerced_semantic_classifier.py" eval \
    --checkpoint "$ROOT/outputs/aid2520_resnet18_classifier/best_classifier.pt" \
    --eval_manifest "$ROOT/data/aid2520/val_eval_manifest.csv" "${sources[@]}" \
    --output_dir "$TSD_EVAL/semantic"
fi

for seed in 42 43 44; do
  seed_out="$OUT/infdit_ucm/seed${seed}"
  for method in all ours; do
    if [[ -f "$seed_out/$method/adapter.pt" && -f "$seed_out/$method/summary.json" ]]; then
      echo "SKIP existing infdit_${method}_seed${seed}" | tee -a "$LOG/stages.log"
      continue
    fi
    args=("$STAR" "$ROOT/run_infdit_lora_experiment.py" --action train --method "$method"
      --output-dir "$seed_out" --train-dir "$ROOT/data/ucmerced/train_hr"
      --eval-manifest "$ROOT/data/ucmerced/val_eval_manifest.csv"
      --seed "$seed" --steps 1000 --batch-size 1 --lr 1e-5
      --rank 8 --alpha 16 --selection "$INF_SEL")
    if [[ "$method" == ours ]]; then args+=(--bypass-policy "$INF_POL"); fi
    run_logged "infdit_${method}_seed${seed}" "${args[@]}"
  done
  for method in all ours; do
    if [[ -f "$seed_out/$method/generation_summary.json" ]] && \
       [[ $(find "$seed_out/$method/images" -type f 2>/dev/null | wc -l) -ge 419 ]]; then
      echo "SKIP existing infdit_generate_${method}_seed${seed}" | tee -a "$LOG/stages.log"
      continue
    fi
    run_logged "infdit_generate_${method}_seed${seed}" \
      "$STAR" "$ROOT/run_infdit_lora_experiment.py" --action generate --method "$method" \
      --output-dir "$seed_out" --eval-manifest "$ROOT/data/ucmerced/val_eval_manifest.csv" \
      --adapter "$seed_out/$method/adapter.pt" --seed 4242 --batch-size 8 \
      --num-sampling-steps 20 --rank 8 --alpha 16
  done
done

INF_EVAL="$OUT/infdit_ucm/evaluation"
inf_sources=()
for seed in 42 43 44; do
  inf_sources+=(--source "All-LoRA-S${seed}=$OUT/infdit_ucm/seed${seed}/all/images")
  inf_sources+=(--source "Ours-S${seed}=$OUT/infdit_ucm/seed${seed}/ours/images")
done
if [[ ! -f "$INF_EVAL/iqa/iqa_metrics_summary.csv" ]]; then
  run_logged infdit_iqa "$IQA" "$ROOT/eval_sr_iqa.py" \
    --eval_manifest "$ROOT/data/ucmerced/val_eval_manifest.csv" \
    --hr_dir "$ROOT/data/ucmerced/val_hr" "${inf_sources[@]}" \
    --output_dir "$INF_EVAL/iqa" \
    --metrics psnr ssim lpips musiq maniqa clipiqa liqe --device cuda --batch_size 8
fi
if [[ ! -f "$INF_EVAL/semantic/semantic_metrics_summary.csv" ]]; then
  run_logged infdit_semantic "$STAR" "$ROOT/ucmerced_semantic_classifier.py" eval \
    --checkpoint "$ROOT/outputs/ucmerced_resnet18_classifier/best_classifier.pt" \
    --eval_manifest "$ROOT/data/ucmerced/val_eval_manifest.csv" "${inf_sources[@]}" \
    --output_dir "$INF_EVAL/semantic"
fi

run_logged summarize "$STAR" "$EXP/summarize.py"
echo "ALL COMPLETE" | tee -a "$LOG/stages.log"
