#!/usr/bin/env python3
"""Retrain and evaluate UCM and AID with the shared L/3 bypass cap."""

from __future__ import annotations

import csv
import json
import os
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path

from run_dac_calibration_ledger import measure_stage


ROOT = Path(__file__).resolve().parent
STAR = "python"
IQA = "python"
SELECTION = Path("outputs/dit4sr_fixed_ucm_k8_policy/selection.json")
NOISE = ["0.05", "0.2", "0.4", "0.6", "0.8", "0.95"]


@dataclass(frozen=True)
class Config:
    key: str
    train_dir: Path
    eval_dir: Path
    manifest: Path
    hr_dir: Path
    classifier: Path
    importance: Path
    threshold: float
    schedule: tuple[str, ...]
    num_eval: int
    train_root: Path
    eval_root: Path
    result_root: Path
    b8_reference_gflops: float
    saved_gflops: float


CONFIGS = (
    Config(
        key="UCM", train_dir=Path("data/ucmerced/train_hr"),
        eval_dir=Path("data/ucmerced/val419_clean_hr"),
        manifest=Path("data/ucmerced/val_eval_manifest.csv"),
        hr_dir=Path("data/ucmerced/val_hr"),
        classifier=Path("outputs/ucmerced_resnet18_classifier/best_classifier.pt"),
        importance=Path(
            "outputs/cross_target_global_threshold_calibration/ucm_global_threshold/"
            "probe/lora_importance_evolution.csv"
        ),
        threshold=0.0635,
        schedule=("0.05:8", "0.2:4", "0.4:6", "0.6:6", "0.8:5", "0.95:6"),
        num_eval=419,
        train_root=Path("outputs/dit4sr_ucm_conservative_ours_train_20261031"),
        eval_root=Path("outputs/dit4sr_ucm_conservative_ours_eval419_20261031"),
        result_root=Path("outputs/dit4sr_ucm_conservative_ours_comparison_20261031"),
        b8_reference_gflops=334.64085580799997,
        saved_gflops=247.031820656,
    ),
    Config(
        key="AID", train_dir=Path("data/aid2520/train_hr"),
        eval_dir=Path("data/aid2520/val_hr"),
        manifest=Path("data/aid2520/val_eval_manifest.csv"),
        hr_dir=Path("data/aid2520/val_hr"),
        classifier=Path("outputs/aid2520_resnet18_classifier/best_classifier.pt"),
        importance=Path(
            "outputs/dit4sr_aid2520_all_lora_1000_seed42/"
            "lora_importance_evolution.csv"
        ),
        threshold=0.0632,
        schedule=("0.05:8", "0.2:8", "0.4:5", "0.6:4", "0.8:6", "0.95:6"),
        num_eval=420,
        train_root=Path("outputs/dit4sr_aid_conservative_ours_train_20261031"),
        eval_root=Path("outputs/dit4sr_aid_conservative_ours_eval420_20261031"),
        result_root=Path("outputs/dit4sr_aid_conservative_ours_comparison_20261031"),
        b8_reference_gflops=327.38600755199997,
        saved_gflops=256.74319976,
    ),
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, data: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def index(path: Path) -> dict[str, dict[str, str]]:
    return {row["method"]: row for row in read_rows(path)}


def run(command: list[str], log: Path | None = None) -> None:
    print("RUN:", " ".join(command), flush=True)
    env = dict(
        os.environ, HF_HOME=".cache/huggingface",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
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


def train_command(cfg: Config, seed: int, output: Path) -> list[str]:
    return [
        STAR, "train_hf_dit4sr_all_lora_importance.py",
        "--model_id", "acceptee/DiT4SR",
        "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
        "--variant", "dit4sr_q", "--loss_mode", "official_flow",
        "--data_dir", str(cfg.train_dir), "--output_dir", str(output),
        "--image_size", "256", "--max_images", "0", "--sr_scale", "4",
        "--dtype", "bf16", "--target", "qv", "--rank", "8", "--alpha", "16",
        "--lora_selection", "metadata", "--lora_block_budget", "8",
        "--lora_selection_file", str(SELECTION),
        "--batch_size", "1", "--num_workers", "0", "--train_steps", "1000",
        "--disable_profiling", "--train_noise_ratios", *NOISE,
        "--lr", "1e-5", "--grad_clip", "1.0", "--seed", str(seed),
        "--profile_seed", "2026", "--checkpoint_every", "250", "--log_every", "10",
        "--blockskip_schedule", *cfg.schedule,
        "--blockskip_min_run", "1", "--blockskip_max_run", "24",
        "--blockskip_max_runs", "24",
        "--blockskip_importance_csv", str(cfg.importance),
        "--blockskip_importance_step", "0", "--protect_selected_lora_blocks",
        "--blockskip_protected_blocks", "transformer_blocks.18", "--local_files_only",
    ]


def train(cfg: Config) -> None:
    cfg.train_root.mkdir(parents=True, exist_ok=True)
    ledger_path = cfg.train_root / "stage_ledger.csv"
    summary_path = cfg.train_root / "multiseed_training_summary.csv"
    ledger: list[dict[str, object]] = read_rows(ledger_path) if ledger_path.is_file() else []
    summary: list[dict[str, object]] = read_rows(summary_path) if summary_path.is_file() else []
    completed = {int(row["seed"]) for row in summary}
    for seed in (42, 43, 44):
        output = cfg.train_root / f"seed{seed}"
        if seed in completed and (output / "lora_adapter.pt").is_file():
            print(f"[{cfg.key} train seed {seed}] completed adapter reused", flush=True)
            continue
        record = measure_stage(
            f"{cfg.key.lower()}_train_seed{seed}", train_command(cfg, seed, output),
            output / "lora_adapter.pt", cfg.train_root, 500, True,
        )
        metadata = json.loads((output / "metadata.json").read_text())
        logs = read_rows(output / "train_log.csv")
        requested = [int(float(row["requested_skip_count"])) for row in logs]
        executed = [int(float(row["skipped_block_count"])) for row in logs]
        ledger.append(record)
        summary.append({
            "seed": seed, "training_images": 1680,
            "train_step_time_s": metadata["train_step_time_s"],
            "experiment_time_s": metadata["experiment_time_s"],
            "measured_wall_s": record["wall_s"],
            "gpu_soc_energy_wh": record.get("gpu_soc_energy_wh", ""),
            "peak_cuda_mem_mb": metadata["peak_cuda_mem_mb"],
            "adapter_size_mb": metadata["adapter_size_mb"],
            "mean_requested_bypass": statistics.mean(requested),
            "mean_executed_bypass": statistics.mean(executed),
            "requested_equals_executed": requested == executed,
            "schedule": "|".join(cfg.schedule),
            "adapter": str(output / "lora_adapter.pt"),
        })
        write_rows(ledger_path, ledger)
        write_rows(summary_path, summary)


def evaluate_sr(cfg: Config) -> None:
    cfg.eval_root.mkdir(parents=True, exist_ok=True)
    aggregate: list[dict[str, object]] = []
    for seed in (42, 43, 44):
        name = f"Ours-Conservative-{cfg.key}-S{seed}"
        output = cfg.eval_root / f"seed{seed}"
        summary = output / "sr_metrics_summary.csv"
        if not summary.is_file():
            run([
                STAR, "eval_hf_dit4sr_sr_metrics.py",
                "--model_id", "acceptee/DiT4SR",
                "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
                "--variant", "dit4sr_q", "--data_dir", str(cfg.eval_dir),
                "--train_dir_for_overlap_check", str(cfg.train_dir),
                "--output_dir", str(output), "--adapter",
                f"{name}={cfg.train_root / f'seed{seed}/lora_adapter.pt'}",
                "--allow_sparse_adapter", "--merge_lora_for_eval", "--skip_baselines",
                "--image_size", "256", "--max_images", str(cfg.num_eval), "--sr_scale", "4",
                "--num_inference_steps", "20", "--eval_seed", "4242",
                "--warmup_images", "1", "--crop_border", "4", "--color_fix", "adain",
                "--target", "qv", "--rank", "8", "--alpha", "16", "--dtype", "bf16",
                "--local_files_only",
            ], cfg.eval_root / f"seed{seed}_eval.log")
        aggregate.append({"seed": seed, **read_rows(summary)[0]})
    write_rows(cfg.eval_root / "sr_metrics_per_seed.csv", aggregate)
    (cfg.eval_root / "protocol.json").write_text(json.dumps({
        "method": "Ours with shared L/3 condition-wise bypass cap",
        "dataset": cfg.key, "threshold": cfg.threshold,
        "schedule": cfg.schedule, "max_bypass_ratio": "1/3",
        "b8_reference_gflops_per_step": cfg.b8_reference_gflops,
        "estimated_saved_gflops_per_step": cfg.saved_gflops,
        "seeds": [42, 43, 44], "num_images": cfg.num_eval,
        "inference_steps": 20, "eval_seed": 4242,
        "color_fix": "adain", "crop_border": 4,
    }, indent=2) + "\n")


def post_eval(cfg: Config) -> None:
    sources: list[str] = []
    for seed in (42, 43, 44):
        name = f"Ours-Conservative-{cfg.key}-S{seed}"
        sources += ["--source", f"{name}={cfg.eval_root / f'seed{seed}/images/{name}'}"]
    iqa = cfg.result_root / "iqa/iqa_metrics_summary.csv"
    if not iqa.is_file():
        run([
            IQA, "eval_sr_iqa.py", "--eval_manifest", str(cfg.manifest),
            "--hr_dir", str(cfg.hr_dir), *sources,
            "--output_dir", str(cfg.result_root / "iqa"), "--metrics",
            "lpips", "musiq", "maniqa", "clipiqa", "liqe",
            "--reference_size", "256",
            "--device", "cuda", "--batch_size", "1", "--log_every", "25",
            "--resume",
        ], cfg.result_root / "iqa_eval.log")
    semantic = cfg.result_root / "semantic/semantic_metrics_summary.csv"
    if not semantic.is_file():
        run([
            STAR, "ucmerced_semantic_classifier.py", "eval",
            "--checkpoint", str(cfg.classifier), "--eval_manifest", str(cfg.manifest),
            *sources, "--output_dir", str(cfg.result_root / "semantic"),
            "--batch_size", "64", "--image_size", "224", "--dtype", "bf16",
            "--num_workers", "2", "--seed", "2026",
        ], cfg.result_root / "semantic_eval.log")

    iq, sem = index(iqa), index(semantic)
    combined: list[dict[str, object]] = []
    for seed in (42, 43, 44):
        name = f"Ours-Conservative-{cfg.key}-S{seed}"
        sr = index(cfg.eval_root / f"seed{seed}/sr_metrics_summary.csv")[name]
        q, s = iq[name], sem[name]
        combined.append({
            "method": f"Ours-Conservative-{cfg.key}", "seed": seed,
            "psnr": float(sr["mean_psnr"]), "ssim": float(sr["mean_ssim"]),
            "inference_time_s_per_image": float(sr["mean_inference_time_s"]),
            "lpips": float(q["mean_lpips"]), "musiq": float(q["mean_musiq"]),
            "maniqa": float(q["mean_maniqa"]), "clipiqa": float(q["mean_clipiqa"]),
            "liqe": float(q["mean_liqe"]), "top1": float(s["top1_accuracy"]),
            "macro_f1": float(s["macro_f1"]),
            "balanced_accuracy": float(s["balanced_accuracy"]),
            "num_images": int(sr["num_images"]),
        })
    result: dict[str, object] = {"method": f"Ours-Conservative-{cfg.key}", "n_seeds": 3}
    for key in (
        "psnr", "ssim", "inference_time_s_per_image", "lpips", "musiq",
        "maniqa", "clipiqa", "liqe", "top1", "macro_f1", "balanced_accuracy",
    ):
        values = [float(row[key]) for row in combined]
        result[f"{key}_mean"] = statistics.mean(values)
        result[f"{key}_sample_std"] = statistics.stdev(values)
    result["num_images_per_seed"] = cfg.num_eval
    write_rows(cfg.result_root / "quality_per_seed.csv", combined)
    write_rows(cfg.result_root / "quality_mean_std.csv", [result])
    print(json.dumps(result, indent=2), flush=True)


def main() -> None:
    for cfg in CONFIGS:
        for required in (
            cfg.train_dir, cfg.eval_dir, cfg.manifest, cfg.hr_dir,
            cfg.classifier, cfg.importance, SELECTION,
        ):
            if not required.exists():
                raise SystemExit(f"Missing required input for {cfg.key}: {required}")
        print(f"=== {cfg.key}: conservative L/3 policy ===", flush=True)
        train(cfg)
        evaluate_sr(cfg)
        post_eval(cfg)
    print("UCM and AID conservative-policy experiments complete.", flush=True)


if __name__ == "__main__":
    main()
