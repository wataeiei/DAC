#!/usr/bin/env python3
"""Resume-safe DOTA Formal v1 adaptation, SR, IQA, and detection pipeline."""

from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STAR = "python"
IQA = "python"
OUT = ROOT / "outputs/dota_formal_v1"
TRAIN = ROOT / "data/dota_pilot_256_v1/train_hr"
TEST = ROOT / "data/dota_pilot_256_v1/test_hr"
MANIFEST = ROOT / "data/dota_pilot_256_v1/test_manifest.csv"
SELECTION = ROOT / "outputs/dit4sr_dota_pilot_v1/selection_for_training.json"
NOISE = ("0.05", "0.2", "0.4", "0.6", "0.8", "0.95")
SCHEDULE = ("0.05:7", "0.2:6", "0.4:4", "0.6:3", "0.8:5", "0.95:4")


def run(command: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        HF_HOME=".cache/huggingface",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    print("RUN:", " ".join(command), flush=True)
    with log.open("a", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            handle.write(line)
            handle.flush()
        if process.wait():
            raise RuntimeError(f"Command failed; see {log}")


def common_train(output: Path, seed: int) -> list[str]:
    return [
        STAR, "train_hf_dit4sr_all_lora_importance.py",
        "--model_id", "acceptee/DiT4SR",
        "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
        "--variant", "dit4sr_q", "--loss_mode", "official_flow",
        "--data_dir", str(TRAIN), "--output_dir", str(output),
        "--image_size", "256", "--max_images", "0", "--sr_scale", "4",
        "--dtype", "bf16", "--target", "qv", "--rank", "8", "--alpha", "16",
        "--batch_size", "1", "--num_workers", "0", "--train_steps", "1000",
        "--train_noise_ratios", *NOISE, "--lr", "1e-5", "--grad_clip", "1.0",
        "--seed", str(seed), "--profile_seed", "2026",
        "--checkpoint_every", "250", "--log_every", "10", "--local_files_only",
    ]


def train_all_lora() -> Path:
    root = OUT / "adaptation/all_lora"
    importance = root / "seed42/lora_importance_evolution.csv"
    for seed in (42, 43, 44):
        output = root / f"seed{seed}"
        adapter = output / "lora_adapter.pt"
        if adapter.is_file():
            print(f"reuse All-LoRA seed {seed}: {adapter}", flush=True)
            continue
        command = common_train(output, seed) + ["--lora_selection", "all"]
        if seed == 42:
            command += [
                "--profile_steps", "0", "--profile_batches", "5",
                "--profile_noise_ratios", *NOISE,
            ]
        else:
            command += ["--disable_profiling"]
        run(command, OUT / f"logs/all_lora_seed{seed}.log")
    if not importance.is_file():
        raise RuntimeError(f"Missing DOTA step-0 importance: {importance}")
    return importance


def train_ours(importance: Path) -> None:
    root = OUT / "adaptation/ours"
    for seed in (42, 43, 44):
        output = root / f"seed{seed}"
        adapter = output / "lora_adapter.pt"
        if adapter.is_file():
            print(f"reuse Ours seed {seed}: {adapter}", flush=True)
            continue
        command = common_train(output, seed) + [
            "--lora_selection", "metadata", "--lora_block_budget", "8",
            "--lora_selection_file", str(SELECTION), "--disable_profiling",
            "--blockskip_schedule", *SCHEDULE,
            "--blockskip_min_run", "1", "--blockskip_max_run", "24",
            "--blockskip_max_runs", "24",
            "--blockskip_importance_csv", str(importance),
            "--blockskip_importance_step", "0", "--protect_selected_lora_blocks",
            "--blockskip_protected_blocks", "transformer_blocks.0", "transformer_blocks.18",
            "--residual_execution", "single_pass",
        ]
        run(command, OUT / f"logs/ours_seed{seed}.log")


def evaluate_sr() -> None:
    output = OUT / "sr_test420"
    summary = output / "sr_metrics_summary.csv"
    if summary.is_file() and len(list(csv.DictReader(summary.open()))) >= 8:
        print("reuse completed Formal-v1 SR evaluation", flush=True)
        return
    adapters: list[str] = []
    for method, group in (("All-LoRA", "all_lora"), ("Ours", "ours")):
        for seed in (42, 43, 44):
            adapters += [
                "--adapter",
                f"{method}-S{seed}={OUT / f'adaptation/{group}/seed{seed}/lora_adapter.pt'}",
            ]
    command = [
        STAR, "eval_hf_dit4sr_sr_metrics.py",
        "--model_id", "acceptee/DiT4SR",
        "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
        "--variant", "dit4sr_q", "--data_dir", str(TEST),
        "--train_dir_for_overlap_check", str(TRAIN),
        "--output_dir", str(output), *adapters, "--allow_sparse_adapter",
        "--image_size", "256", "--max_images", "420", "--sr_scale", "4",
        "--num_inference_steps", "20", "--eval_seed", "4242",
        "--warmup_images", "1", "--crop_border", "4", "--color_fix", "adain",
        "--target", "qv", "--rank", "8", "--alpha", "16", "--dtype", "bf16",
        "--local_files_only",
    ]
    run(command, OUT / "logs/sr_test420.log")


def evaluate_iqa() -> None:
    output = OUT / "iqa_test420"
    summary = output / "iqa_metrics_summary.csv"
    if summary.is_file():
        print("reuse completed Formal-v1 IQA evaluation", flush=True)
        return
    image_root = OUT / "sr_test420/images"
    sources: list[str] = []
    for method in (
        "Bicubic", "Base-DiT4SR", "All-LoRA-S42", "All-LoRA-S43",
        "All-LoRA-S44", "Ours-S42", "Ours-S43", "Ours-S44",
    ):
        sources += ["--source", f"{method}={image_root / method}"]
    command = [
        IQA, "eval_sr_iqa.py", "--eval_manifest", str(MANIFEST),
        "--hr_dir", str(TEST), *sources, "--output_dir", str(output),
        "--metrics", "lpips", "musiq", "maniqa", "clipiqa", "liqe",
        "--reference_size", "256", "--device", "cuda", "--batch_size", "1",
        "--log_every", "25", "--resume",
    ]
    run(command, OUT / "logs/iqa_test420.log")


def evaluate_detection() -> None:
    final = OUT / "detection/formal_metrics_all.json"
    if final.is_file():
        print("reuse completed Formal-v1 detection evaluation", flush=True)
        return
    run([STAR, "prepare_dota_formal_v1_eval_views.py"], OUT / "logs/prepare_detector_views.log")
    run([STAR, "eval_dota_formal_v1_detector.py"], OUT / "logs/detection_test420.log")


def freeze_detector_record() -> None:
    weights = OUT / "detector/weights/best.pt"
    record = {
        "protocol": "DOTA Formal v1",
        "weights": str(weights),
        "checkpoint_selection": "best monitoring mAP50-95",
        "ap_curve_confidence": 0.001,
        "nms_iou": 0.7,
        "fixed_count_confidence": 0.5,
        "fixed_count_polygon_iou": 0.5,
        "fixed_count_threshold_source": "monitor split",
    }
    (OUT / "frozen_detector.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    weights = OUT / "detector/weights/best.pt"
    results = OUT / "detector/results.csv"
    if not weights.is_file() or not results.is_file() or sum(1 for _ in results.open()) < 101:
        raise SystemExit("Formal detector is not yet complete (requires 100 recorded epochs).")
    freeze_detector_record()
    importance = train_all_lora()
    train_ours(importance)
    evaluate_sr()
    evaluate_iqa()
    evaluate_detection()
    print("DOTA Formal v1 main pipeline complete.", flush=True)


if __name__ == "__main__":
    main()
