#!/usr/bin/env python3
"""Matched AID ablations for the final DiT4SR-Q single-pass implementation."""

from __future__ import annotations

import csv
import json
import os
import statistics
import subprocess
from pathlib import Path

from run_dac_calibration_ledger import measure_stage


ROOT = Path(__file__).resolve().parent
STAR = "python"
IQA = "python"
TRAIN_DIR = Path("data/aid2520/train_hr")
EVAL_DIR = Path("data/aid2520/val_hr")
MANIFEST = Path("data/aid2520/val_eval_manifest.csv")
CLASSIFIER = Path("outputs/aid2520_resnet18_classifier/best_classifier.pt")
SELECTION = Path("outputs/dit4sr_fixed_ucm_k8_policy/selection.json")
IMPORTANCE = Path("outputs/dit4sr_aid2520_all_lora_1000_seed42/lora_importance_evolution.csv")
STATIC_POLICY = Path("outputs/dit4sr_aid_ablation_singlepass_20261102/static_policy/static_bypass_policy.json")
OUT = Path("outputs/dit4sr_aid_ablation_singlepass_20261102")
TRAIN_ROOT = OUT / "train"
EVAL_ROOT = OUT / "eval420"
RESULT_ROOT = OUT / "results"
NOISE = ["0.05", "0.2", "0.4", "0.6", "0.8", "0.95"]
SEEDS = (42, 43, 44)
METHODS = ("Grad-Top8-Native-K8", "Controller-B0", "Static-B8", "Dynamic-B8")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index(path: Path) -> dict[str, dict[str, str]]:
    return {row["method"]: row for row in read_rows(path)}


def run(command: list[str], log: Path | None = None) -> None:
    env = dict(
        os.environ,
        HF_HOME=".cache/huggingface",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    print("RUN:", " ".join(command), flush=True)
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


def method_args(method: str) -> list[str]:
    common_controller = [
        "--blockskip_min_run", "1", "--blockskip_max_run", "24",
        "--blockskip_max_runs", "24",
        "--blockskip_protected_blocks", "transformer_blocks.18",
        "--residual_execution", "single_pass",
    ]
    if method == "Grad-Top8-Native-K8":
        return ["--residual_execution", "single_pass"]
    if method == "Controller-B0":
        return ["--controller_b0", *common_controller]
    if method == "Static-B8":
        payload = json.loads(STATIC_POLICY.read_text(encoding="utf-8"))
        return ["--fixed_skip_blocks", *payload["selected_bypass_blocks"], *common_controller]
    if method == "Dynamic-B8":
        schedule = [item for ratio in NOISE for item in (f"{ratio}:8",)]
        return [
            "--blockskip_schedule", *schedule,
            "--blockskip_importance_csv", str(IMPORTANCE),
            "--blockskip_importance_step", "0",
            "--protect_selected_lora_blocks",
            *common_controller,
        ]
    raise ValueError(method)


def train_command(method: str, seed: int, output: Path) -> list[str]:
    return [
        STAR, "train_hf_dit4sr_all_lora_importance.py",
        "--model_id", "acceptee/DiT4SR",
        "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
        "--variant", "dit4sr_q", "--loss_mode", "official_flow",
        "--data_dir", str(TRAIN_DIR), "--output_dir", str(output),
        "--image_size", "256", "--max_images", "0", "--sr_scale", "4",
        "--dtype", "bf16", "--target", "qv", "--rank", "8", "--alpha", "16",
        "--lora_selection", "metadata", "--lora_block_budget", "8",
        "--lora_selection_file", str(SELECTION),
        "--batch_size", "1", "--num_workers", "0", "--train_steps", "1000",
        "--disable_profiling", "--train_noise_ratios", *NOISE,
        "--lr", "1e-5", "--grad_clip", "1.0", "--seed", str(seed),
        "--profile_seed", "2026", "--checkpoint_every", "0", "--log_every", "10",
        "--local_files_only", *method_args(method),
    ]


def train_all() -> None:
    TRAIN_ROOT.mkdir(parents=True, exist_ok=True)
    ledger_path = TRAIN_ROOT / "stage_ledger.csv"
    summary_path = TRAIN_ROOT / "training_per_seed.csv"
    ledger: list[dict[str, object]] = read_rows(ledger_path) if ledger_path.is_file() else []
    summary: list[dict[str, object]] = read_rows(summary_path) if summary_path.is_file() else []
    completed = {(row["method"], int(row["seed"])) for row in summary}
    for seed in SEEDS:
        for method in METHODS:
            output = TRAIN_ROOT / method.lower().replace("-", "_") / f"seed{seed}"
            if (method, seed) in completed and (output / "lora_adapter.pt").is_file():
                print(f"[{method} seed {seed}] reuse completed adapter", flush=True)
                continue
            record = measure_stage(
                f"aid_{method.lower()}_seed{seed}", train_command(method, seed, output),
                output / "lora_adapter.pt", TRAIN_ROOT, 500, True,
            )
            meta = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            logs = read_rows(output / "train_log.csv")
            requested = [int(float(row.get("requested_skip_count", 0) or 0)) for row in logs]
            executed = [int(float(row.get("skipped_block_count", 0) or 0)) for row in logs]
            fallbacks = [int(float(row.get("blockskip_fallback_count", 0) or 0)) for row in logs]
            ledger.append(record)
            summary.append({
                "method": method, "seed": seed, "train_steps": 1000,
                "train_step_time_s": meta["train_step_time_s"],
                "experiment_time_s": meta["experiment_time_s"],
                "measured_wall_s": record["wall_s"],
                "gpu_soc_energy_wh": record.get("gpu_soc_energy_wh", ""),
                "peak_cuda_mem_mb": meta["peak_cuda_mem_mb"],
                "adapter_size_mb": meta["adapter_size_mb"],
                "mean_requested_bypass": statistics.mean(requested),
                "mean_executed_bypass": statistics.mean(executed),
                "requested_equals_executed": requested == executed,
                "fallback_total": sum(fallbacks),
                "adapter": str(output / "lora_adapter.pt"),
            })
            write_rows(ledger_path, ledger)
            write_rows(summary_path, summary)


def eval_all() -> None:
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        method_dir = method.lower().replace("-", "_")
        for seed in SEEDS:
            name = f"{method}-S{seed}"
            output = EVAL_ROOT / method_dir / f"seed{seed}"
            summary = output / "sr_metrics_summary.csv"
            if summary.is_file():
                print(f"[{name}] reuse completed SR evaluation", flush=True)
                continue
            run([
                STAR, "eval_hf_dit4sr_sr_metrics.py",
                "--model_id", "acceptee/DiT4SR",
                "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
                "--variant", "dit4sr_q", "--data_dir", str(EVAL_DIR),
                "--train_dir_for_overlap_check", str(TRAIN_DIR),
                "--output_dir", str(output), "--adapter",
                f"{name}={TRAIN_ROOT / method_dir / f'seed{seed}' / 'lora_adapter.pt'}",
                "--allow_sparse_adapter", "--merge_lora_for_eval", "--skip_baselines",
                "--image_size", "256", "--max_images", "420", "--sr_scale", "4",
                "--num_inference_steps", "20", "--eval_seed", "4242",
                "--warmup_images", "1", "--crop_border", "4", "--color_fix", "adain",
                "--target", "qv", "--rank", "8", "--alpha", "16", "--dtype", "bf16",
                "--local_files_only",
            ], EVAL_ROOT / "logs" / f"{method_dir}_seed{seed}.log")


def post_eval() -> None:
    sources: list[str] = []
    for method in METHODS:
        method_dir = method.lower().replace("-", "_")
        for seed in SEEDS:
            name = f"{method}-S{seed}"
            sources += ["--source", f"{name}={EVAL_ROOT / method_dir / f'seed{seed}' / 'images' / name}"]
    iqa = RESULT_ROOT / "iqa/iqa_metrics_summary.csv"
    if not iqa.is_file():
        run([
            IQA, "eval_sr_iqa.py", "--eval_manifest", str(MANIFEST),
            "--hr_dir", str(EVAL_DIR), *sources,
            "--output_dir", str(RESULT_ROOT / "iqa"), "--metrics",
            "lpips", "musiq", "maniqa", "clipiqa", "liqe",
            "--reference_size", "256", "--device", "cuda", "--batch_size", "1",
            "--log_every", "25", "--resume",
        ], RESULT_ROOT / "logs/iqa.log")
    semantic = RESULT_ROOT / "semantic/semantic_metrics_summary.csv"
    if not semantic.is_file():
        run([
            STAR, "ucmerced_semantic_classifier.py", "eval",
            "--checkpoint", str(CLASSIFIER), "--eval_manifest", str(MANIFEST),
            *sources, "--output_dir", str(RESULT_ROOT / "semantic"),
            "--batch_size", "64", "--image_size", "224", "--dtype", "bf16",
            "--num_workers", "2", "--seed", "2026",
        ], RESULT_ROOT / "logs/semantic.log")

    iq, sem = index(iqa), index(semantic)
    per_seed: list[dict[str, object]] = []
    for method in METHODS:
        method_dir = method.lower().replace("-", "_")
        for seed in SEEDS:
            name = f"{method}-S{seed}"
            sr = index(EVAL_ROOT / method_dir / f"seed{seed}" / "sr_metrics_summary.csv")[name]
            q, s = iq[name], sem[name]
            per_seed.append({
                "method": method, "seed": seed,
                "psnr": float(sr["mean_psnr"]), "ssim": float(sr["mean_ssim"]),
                "inference_time_s": float(sr["mean_inference_time_s"]),
                "lpips": float(q["mean_lpips"]), "musiq": float(q["mean_musiq"]),
                "maniqa": float(q["mean_maniqa"]), "clipiqa": float(q["mean_clipiqa"]),
                "liqe": float(q["mean_liqe"]), "top1": float(s["top1_accuracy"]),
                "macro_f1": float(s["macro_f1"]),
                "balanced_accuracy": float(s["balanced_accuracy"]), "num_images": 420,
            })
    write_rows(RESULT_ROOT / "quality_per_seed.csv", per_seed)
    means: list[dict[str, object]] = []
    metrics = ("psnr", "ssim", "inference_time_s", "lpips", "musiq", "maniqa", "clipiqa", "liqe", "top1", "macro_f1", "balanced_accuracy")
    timing = read_rows(TRAIN_ROOT / "training_per_seed.csv")
    for method in METHODS:
        rows = [row for row in per_seed if row["method"] == method]
        trows = [row for row in timing if row["method"] == method]
        result: dict[str, object] = {"method": method, "num_seeds": 3, "num_images_per_seed": 420}
        for metric in metrics:
            values = [float(row[metric]) for row in rows]
            result[f"{metric}_mean"] = statistics.mean(values)
            result[f"{metric}_sample_std"] = statistics.stdev(values)
        for metric in ("train_step_time_s", "measured_wall_s", "peak_cuda_mem_mb", "mean_executed_bypass"):
            values = [float(row[metric]) for row in trows]
            result[f"{metric}_mean"] = statistics.mean(values)
            result[f"{metric}_sample_std"] = statistics.stdev(values)
        means.append(result)
    write_rows(RESULT_ROOT / "quality_time_mean_std.csv", means)
    (RESULT_ROOT / "protocol.json").write_text(json.dumps({
        "backbone": "DiT4SR-Q", "dataset": "AID", "train_images": 1680,
        "eval_split": "validation420", "seeds": list(SEEDS), "train_steps": 1000,
        "residual_execution": "single_pass", "lora_blocks": [0,1,5,12,13,14,15,17],
        "protected_blocks": [18], "methods": list(METHODS),
        "native_k8_equivalence": "Grad-Top8-Native-K8 uses the selected eight blocks, no controller, and no bypass.",
    }, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    for path in (TRAIN_DIR, EVAL_DIR, MANIFEST, CLASSIFIER, SELECTION, IMPORTANCE, STATIC_POLICY):
        if not path.exists():
            raise SystemExit(f"Missing required input: {path}")
    train_all()
    eval_all()
    post_eval()
    print("AID matched single-pass ablation complete.", flush=True)


if __name__ == "__main__":
    main()
