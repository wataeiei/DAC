#!/usr/bin/env python3
"""NWPU Ours with a per-condition maximum of eight bypassed blocks."""

from __future__ import annotations

import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from run_dac_calibration_ledger import measure_stage


ROOT = Path(__file__).resolve().parent
STAR = os.environ.get("DAC_PYTHON", sys.executable)
IQA = os.environ.get("DAC_IQA_PYTHON", STAR)
DATA = Path("data/nwpu2520")
SELECTION = Path("outputs/dit4sr_fixed_ucm_k8_policy/selection.json")
CLASSIFIER = Path("outputs/nwpu2520_v11_classifier_20261029/best_classifier.pt")
TRAIN = Path("outputs/dit4sr_nwpu2520_maxb8_ours_train_20261030")
EVAL = Path("outputs/dit4sr_nwpu2520_maxb8_ours_test420_20261030")
RESULT = Path("outputs/dit4sr_nwpu2520_maxb8_ours_comparison_20261030")
IMPORTANCE = Path(
    "outputs/nwpu2520_v11_global_threshold_calibration_20261029/"
    "probe/lora_importance_evolution.csv"
)
NOISE = ["0.05", "0.2", "0.4", "0.6", "0.8", "0.95"]
THRESHOLD = 0.0634
SCHEDULE = ["0.05:8", "0.2:5", "0.4:5", "0.6:5", "0.8:5", "0.95:6"]


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write(path: Path, data: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        out = csv.DictWriter(handle, fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)


def indexed(path: Path) -> dict[str, dict[str, str]]:
    return {row["method"]: row for row in rows(path)}


def run(command: list[str], log: Path | None = None) -> None:
    print("RUN:", " ".join(command), flush=True)
    env = dict(
        os.environ,
        HF_HOME=os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    if log is None:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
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


def train_command(seed: int, output: Path) -> list[str]:
    return [
        STAR, "train_hf_dit4sr_all_lora_importance.py",
        "--model_id", "acceptee/DiT4SR",
        "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
        "--variant", "dit4sr_q", "--loss_mode", "official_flow",
        "--data_dir", str(DATA / "train_hr"), "--output_dir", str(output),
        "--image_size", "256", "--max_images", "0", "--sr_scale", "4",
        "--dtype", "bf16", "--target", "qv", "--rank", "8", "--alpha", "16",
        "--lora_selection", "metadata", "--lora_block_budget", "8",
        "--lora_selection_file", str(SELECTION),
        "--batch_size", "1", "--num_workers", "0", "--train_steps", "1000",
        "--disable_profiling", "--train_noise_ratios", *NOISE,
        "--lr", "1e-5", "--grad_clip", "1.0", "--seed", str(seed),
        "--profile_seed", "2026", "--checkpoint_every", "250",
        "--log_every", "10",
        "--blockskip_schedule", *SCHEDULE,
        "--blockskip_min_run", "1", "--blockskip_max_run", "24",
        "--blockskip_max_runs", "24",
        "--blockskip_importance_csv", str(IMPORTANCE),
        "--blockskip_importance_step", "0",
        "--protect_selected_lora_blocks",
        "--blockskip_protected_blocks", "transformer_blocks.18",
        "--local_files_only",
    ]


def train() -> None:
    TRAIN.mkdir(parents=True, exist_ok=True)
    ledger_path = TRAIN / "stage_ledger.csv"
    summary_path = TRAIN / "multiseed_training_summary.csv"
    ledger: list[dict[str, object]] = rows(ledger_path) if ledger_path.is_file() else []
    summary: list[dict[str, object]] = rows(summary_path) if summary_path.is_file() else []
    completed = {int(row["seed"]) for row in summary}
    for seed in (42, 43, 44):
        output = TRAIN / f"seed{seed}"
        if seed in completed and (output / "lora_adapter.pt").is_file():
            print(f"[train_seed{seed}] existing completed adapter reused", flush=True)
            continue
        record = measure_stage(
            f"train_seed{seed}", train_command(seed, output),
            output / "lora_adapter.pt", TRAIN, 500, True,
        )
        ledger.append(record)
        meta = json.loads((output / "metadata.json").read_text())
        log_rows = rows(output / "train_log.csv")
        summary.append({
            "seed": seed, "training_images": 1680, "training_classes": 45,
            "train_step_time_s": meta["train_step_time_s"],
            "experiment_time_s": meta["experiment_time_s"],
            "measured_wall_s": record["wall_s"],
            "gpu_soc_energy_wh": record.get("gpu_soc_energy_wh", ""),
            "peak_cuda_mem_mb": meta["peak_cuda_mem_mb"],
            "adapter_size_mb": meta["adapter_size_mb"],
            "trainable_parameters": meta["trainable_lora_params"],
            "mean_executed_bypass": statistics.mean(
                int(float(row["skipped_block_count"])) for row in log_rows
            ),
            "selected_blocks": "|".join(meta["selected_lora_blocks"]),
            "adapter": str(output / "lora_adapter.pt"),
        })
        write(ledger_path, ledger)
        write(summary_path, summary)


def evaluate_sr() -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    aggregate: list[dict[str, object]] = []
    for seed in (42, 43, 44):
        name = f"Ours-MaxB8-S{seed}"
        output = EVAL / f"seed{seed}"
        summary = output / "sr_metrics_summary.csv"
        if not summary.is_file():
            run([
                STAR, "eval_hf_dit4sr_sr_metrics.py",
                "--model_id", "acceptee/DiT4SR",
                "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
                "--variant", "dit4sr_q", "--data_dir", str(DATA / "test_hr"),
                "--train_dir_for_overlap_check", str(DATA / "train_hr"),
                "--output_dir", str(output), "--adapter",
                f"{name}={TRAIN / f'seed{seed}/lora_adapter.pt'}",
                "--allow_sparse_adapter", "--merge_lora_for_eval", "--skip_baselines",
                "--image_size", "256", "--max_images", "420", "--sr_scale", "4",
                "--num_inference_steps", "20", "--eval_seed", "4242",
                "--warmup_images", "1", "--crop_border", "4", "--color_fix", "adain",
                "--target", "qv", "--rank", "8", "--alpha", "16", "--dtype", "bf16",
                "--local_files_only",
            ], EVAL / f"seed{seed}_eval.log")
        aggregate.append({"seed": seed, **rows(summary)[0]})
    write(EVAL / "sr_metrics_per_seed.csv", aggregate)
    (EVAL / "protocol.json").write_text(json.dumps({
        "method": "Ours-MaxB8", "train_images": 1680,
        "test_images": 420, "pixel_overlap": 0, "seeds": [42, 43, 44],
        "selection": str(SELECTION),
        "global_threshold": THRESHOLD, "max_bypass_per_condition": 8,
        "bypass_schedule": SCHEDULE, "backward_bypass": True,
        "inference_steps": 20, "eval_seed": 4242, "color_fix": "adain",
        "crop_border": 4,
    }, indent=2) + "\n")


def post_eval() -> None:
    sources: list[str] = []
    for seed in (42, 43, 44):
        name = f"Ours-MaxB8-S{seed}"
        sources += ["--source", f"{name}={EVAL / f'seed{seed}/images/{name}'}"]
    iqa = RESULT / "iqa/iqa_metrics_summary.csv"
    if not iqa.is_file():
        run([
            IQA, "eval_sr_iqa.py", "--eval_manifest", str(DATA / "test_eval_manifest.csv"),
            "--hr_dir", str(DATA / "test_hr"), *sources,
            "--output_dir", str(RESULT / "iqa"), "--metrics",
            "lpips", "musiq", "maniqa", "clipiqa", "liqe",
            "--device", "cuda", "--batch_size", "16", "--log_every", "25",
        ])
    semantic = RESULT / "semantic/semantic_metrics_summary.csv"
    if not semantic.is_file():
        run([
            STAR, "ucmerced_semantic_classifier.py", "eval",
            "--checkpoint", str(CLASSIFIER),
            "--eval_manifest", str(DATA / "test_eval_manifest.csv"), *sources,
            "--output_dir", str(RESULT / "semantic"), "--batch_size", "64",
            "--image_size", "224", "--dtype", "bf16", "--num_workers", "2",
            "--seed", "2026",
        ])

    iq = indexed(iqa)
    sem = indexed(semantic)
    combined: list[dict[str, object]] = []
    for seed in (42, 43, 44):
        name = f"Ours-MaxB8-S{seed}"
        sr = indexed(EVAL / f"seed{seed}/sr_metrics_summary.csv")[name]
        q, s = iq[name], sem[name]
        combined.append({
            "method": "Ours-MaxB8", "seed": seed,
            "psnr": float(sr["mean_psnr"]), "ssim": float(sr["mean_ssim"]),
            "lpips": float(q["mean_lpips"]), "musiq": float(q["mean_musiq"]),
            "maniqa": float(q["mean_maniqa"]), "clipiqa": float(q["mean_clipiqa"]),
            "liqe": float(q["mean_liqe"]), "top1": float(s["top1_accuracy"]),
            "macro_f1": float(s["macro_f1"]),
            "balanced_accuracy": float(s["balanced_accuracy"]),
            "num_images": int(sr["num_images"]),
        })
    summary: dict[str, object] = {"method": "Ours-MaxB8", "n_seeds": 3}
    for key in [
        "psnr", "ssim", "lpips", "musiq", "maniqa", "clipiqa", "liqe",
        "top1", "macro_f1", "balanced_accuracy",
    ]:
        values = [float(row[key]) for row in combined]
        summary[f"{key}_mean"] = statistics.mean(values)
        summary[f"{key}_sample_std"] = statistics.stdev(values)
    summary["num_images_per_seed"] = 420
    write(RESULT / "quality_per_seed.csv", combined)
    write(RESULT / "quality_mean_std.csv", [summary])
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    for required in (
        DATA / "train_hr", DATA / "test_hr", SELECTION, CLASSIFIER, IMPORTANCE
    ):
        if not required.exists():
            raise SystemExit(f"Missing required input: {required}")
    train()
    evaluate_sr()
    post_eval()
    print("NWPU Ours-MaxB8 evaluation complete.", flush=True)


if __name__ == "__main__":
    main()
