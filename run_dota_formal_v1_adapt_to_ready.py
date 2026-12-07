#!/usr/bin/env python3
"""Measure DOTA Formal-v1 adaptation, save, and synchronized reload only."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import run_dac_end_to_end_benchmark as benchmark
from measure_dac_reload_boundaries import integrate
from run_dota_formal_v1_after_detector import common_train, OUT, ROOT, SCHEDULE, SELECTION, STAR, TEST, TRAIN


LABELS = {"all-lora": "All-LoRA", "ours": "Ours"}


def run_logged(command: list[str], log_path: Path, env: dict[str, str]) -> tuple[float, int]:
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    return time.perf_counter() - started, process.returncode


def reload_command(adapter: Path, label: str, destination: Path, sparse: bool) -> list[str]:
    command = [
        STAR, "eval_hf_dit4sr_sr_metrics.py",
        "--model_id", "acceptee/DiT4SR",
        "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
        "--variant", "dit4sr_q", "--data_dir", str(TEST),
        "--train_dir_for_overlap_check", str(TRAIN), "--output_dir", str(destination),
        "--adapter", f"{label}={adapter}", "--image_size", "256", "--max_images", "1",
        "--sr_scale", "4", "--num_inference_steps", "20", "--eval_seed", "4242",
        "--warmup_images", "1", "--crop_border", "4", "--color_fix", "adain",
        "--dtype", "bf16", "--target", "qv", "--rank", "8", "--alpha", "16",
        "--skip_baselines", "--ready_only", "--local_files_only",
    ]
    if sparse:
        command.append("--allow_sparse_adapter")
    return command


def train_command(method: str, seed: int, destination: Path) -> list[str]:
    command = common_train(destination, seed)
    # The measured run excludes policy profiling and avoids intermediate saves.
    checkpoint = command.index("--checkpoint_every")
    command[checkpoint + 1] = "0"
    if method == "all-lora":
        return command + ["--lora_selection", "all", "--disable_profiling"]
    importance = OUT / "adaptation/all_lora/seed42/lora_importance_evolution.csv"
    return command + [
        "--lora_selection", "metadata", "--lora_block_budget", "8",
        "--lora_selection_file", str(SELECTION), "--disable_profiling",
        "--blockskip_schedule", *SCHEDULE,
        "--blockskip_min_run", "1", "--blockskip_max_run", "24", "--blockskip_max_runs", "24",
        "--blockskip_importance_csv", str(importance), "--blockskip_importance_step", "0",
        "--protect_selected_lora_blocks",
        "--blockskip_protected_blocks", "transformer_blocks.0", "transformer_blocks.18",
        "--residual_execution", "single_pass",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "adapt_to_ready")
    parser.add_argument("--power-interval-ms", type=int, default=100)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, HF_HOME=".cache/huggingface", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    order = [(42, "all-lora"), (42, "ours"), (43, "ours"), (43, "all-lora"), (44, "all-lora"), (44, "ours")]
    protocol = {
        "dataset": "DOTA Formal v1 reconstructed split",
        "boundary": "adaptation start -> final adapter save -> synchronized CUDA-ready reload",
        "excluded": ["SR generation", "quality evaluation", "IQA", "detection", "policy calibration"],
        "power_scope": "VDD_GPU_SOC combined GPU+SoC rail",
        "power_interval_ms": args.power_interval_ms,
        "run_order": order,
        "ours_schedule": [7, 6, 4, 3, 5, 4],
        "ours_residual_execution": "single_pass",
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    rows = []
    for seed, method in order:
        label = LABELS[method]
        run_dir = args.output / f"seed{seed}" / method.replace("-", "_")
        train_dir, ready_dir = run_dir / "train", run_dir / "ready"
        run_dir.mkdir(parents=True)
        train = train_command(method, seed, train_dir)
        adapter = train_dir / "lora_adapter.pt"
        reload = reload_command(adapter, label, ready_dir, method == "ours")
        (run_dir / "commands.json").write_text(json.dumps({"train": train, "reload": reload}, indent=2) + "\n")
        print(f"[{label} seed {seed}] adapt-to-ready", flush=True)
        monitor = benchmark.PowerMonitor(run_dir / "power.csv", args.power_interval_ms)
        started_epoch, started = time.time(), time.perf_counter()
        monitor.start()
        try:
            adapt_s, code = run_logged(train, run_dir / "adapt.log", env)
            if code or not adapter.is_file():
                raise RuntimeError(f"training failed: {label} seed {seed}")
            reload_started = time.perf_counter()
            reload_s, code = run_logged(reload, run_dir / "reload.log", env)
            ready_path = ready_dir / "ready.json"
            if code or not ready_path.is_file():
                raise RuntimeError(f"reload failed: {label} seed {seed}")
            ready = json.loads(ready_path.read_text())
            ready_epoch = float(ready["ready_epoch_s"])
            ready_mono = float(ready["ready_monotonic_s"])
        finally:
            sampled_s = time.perf_counter() - started
            power_summary = monitor.stop(sampled_s)
        boundary_s = ready_mono - started
        energy = integrate(monitor.samples, 0.0, ready_epoch - monitor._started)
        metadata = json.loads((train_dir / "metadata.json").read_text())
        row = {
            "method": label, "seed": seed, "adapt_to_ready_s": boundary_s,
            "adapt_and_save_subprocess_s": adapt_s,
            "reload_to_ready_s": ready_mono - reload_started,
            "gpu_soc_energy_wh": energy,
            "mean_gpu_soc_power_w": energy * 3600 / boundary_s,
            "peak_gpu_soc_power_w": power_summary["peak_gpu_soc_power_w"],
            "adapter_size_mib": metadata["adapter_size_mb"],
            "peak_process_cuda_mem_mib": metadata["peak_cuda_mem_mb"],
            "train_compute_s": metadata["train_step_time_s"],
            "adapter_checkpoint_s": metadata["checkpoint_time_s"],
            "boundary_started_epoch_s": started_epoch, "ready_epoch_s": ready_epoch,
        }
        rows.append(row)
        with (args.output / "per_seed.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row)); writer.writeheader(); writer.writerows(rows)
        (run_dir / "result.json").write_text(json.dumps(row, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    summary = []
    for label in LABELS.values():
        selected = [row for row in rows if row["method"] == label]
        item = {"method": label, "num_seeds": len(selected)}
        for metric in ("adapt_to_ready_s", "gpu_soc_energy_wh", "peak_process_cuda_mem_mib", "adapter_size_mib"):
            values = [float(row[metric]) for row in selected]
            item[f"{metric}_mean"] = statistics.fmean(values)
            item[f"{metric}_sample_std"] = statistics.stdev(values)
        summary.append(item)
    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)


if __name__ == "__main__":
    main()
