#!/usr/bin/env python3
"""Continuously measure AID adaptation, adapter save, and CUDA-ready reload.

The GPU+SoC power monitor starts immediately before the adaptation subprocess
and stops after the reloaded adapter has reached a synchronized CUDA-ready
state. No SR image, IQA metric, classifier result, or detector result is
generated inside the measured boundary.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import run_dac_end_to_end_benchmark as benchmark
from measure_dac_reload_boundaries import integrate


ROOT = Path(__file__).resolve().parent
LABELS = {"all-lora": "All-LoRA", "ours": "Ours"}


def run_logged(command: list[str], log_path: Path, env: dict[str, str]) -> tuple[float, int]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return time.perf_counter() - started, process.returncode


def ready_command(sr_command: list[str], destination: Path) -> list[str]:
    command = list(sr_command)
    command[command.index("--output_dir") + 1] = str(destination)
    command[command.index("--max_images") + 1] = "1"
    for flag in ("--baseline_results_csv", "--train_dir_for_overlap_check"):
        if flag in command:
            index = command.index(flag)
            del command[index:index + 2]
    for flag in ("--save_images", "--eval_seed_from_filename_index"):
        if flag in command:
            command.remove(flag)
    command.extend(["--skip_baselines", "--ready_only"])
    return command


def base_arguments(method: str, seed: int, output: Path) -> argparse.Namespace:
    args = benchmark.build_parser().parse_args([
        "--mode", "full",
        "--methods", method,
        "--seeds", str(seed),
        "--output-root", str(output),
        "--python", "python",
        "--iqa-python", "python",
        "--bypass-schedule", "0.05:8", "0.2:8", "0.4:5", "0.6:4", "0.8:6", "0.95:6",
        "--residual-execution", "single_pass",
    ])
    args.train_steps = 1000
    args.train_max_images = 0
    args.eval_max_images = 1
    # Match the finalized training protocols used by each method.
    args.reset_seed_after_lora_injection = method == "all-lora"
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=tuple(LABELS), default=list(LABELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--power-interval-ms", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        HF_HOME=".cache/huggingface",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    rows: list[dict] = []
    run_order = []
    for seed in args.seeds:
        preferred = ["all-lora", "ours"] if seed % 2 == 0 else ["ours", "all-lora"]
        run_order.extend((seed, method) for method in preferred if method in args.methods)

    protocol = {
        "boundary": "adaptation start -> adapter save -> synchronized CUDA-ready reload",
        "excluded": ["SR inference", "image generation", "IQA", "classification", "DOTA detection"],
        "methods": args.methods,
        "seeds": args.seeds,
        "run_order": run_order,
        "power_scope": "VDD_GPU_SOC combined GPU+SoC rail",
        "power_interval_ms": args.power_interval_ms,
        "ours_schedule": [8, 8, 5, 4, 6, 6],
        "ours_residual_execution": "single_pass",
        "offline_policy_calibration_included": False,
    }
    benchmark.atomic_json(args.output / "protocol.json", protocol)

    for seed, method in run_order:
        label = LABELS[method]
        run_dir = args.output / f"seed{seed}" / method.replace("-", "_")
        train_dir = run_dir / "train"
        ready_dir = run_dir / "ready"
        run_dir.mkdir(parents=True, exist_ok=True)
        method_args = base_arguments(method, seed, args.output)
        commands = benchmark.method_commands(
            method_args, method, seed, run_dir, method_args.eval_manifest
        )
        train_command, adapter = commands["adapt_and_save"]
        reload_command = ready_command(commands["reload_and_sr"][0], ready_dir)
        benchmark.atomic_json(run_dir / "commands.json", {
            "adapt_and_save": train_command,
            "reload_to_ready": reload_command,
        })
        print(f"[{label} seed {seed}] continuous adapt-to-ready", flush=True)
        if args.dry_run:
            continue

        monitor = benchmark.PowerMonitor(run_dir / "power.csv", args.power_interval_ms)
        boundary_started_epoch = time.time()
        boundary_started_mono = time.perf_counter()
        monitor.start()
        try:
            adapt_wall_s, code = run_logged(train_command, run_dir / "adapt.log", env)
            if code != 0 or not adapter.is_file():
                raise RuntimeError(f"adaptation failed for {label} seed {seed}: returncode={code}")
            reload_started_epoch = time.time()
            reload_started_mono = time.perf_counter()
            reload_process_wall_s, code = run_logged(
                reload_command, run_dir / "reload.log", env
            )
            ready_path = ready_dir / "ready.json"
            if code != 0 or not ready_path.is_file():
                raise RuntimeError(f"reload failed for {label} seed {seed}: returncode={code}")
            ready = json.loads(ready_path.read_text(encoding="utf-8"))
            ready_epoch = float(ready["ready_epoch_s"])
            ready_mono = float(ready["ready_monotonic_s"])
        finally:
            sampled_wall_s = time.perf_counter() - boundary_started_mono
            power_summary = monitor.stop(sampled_wall_s)

        boundary_s = ready_mono - boundary_started_mono
        energy_wh = integrate(monitor.samples, 0.0, ready_epoch - monitor._started)
        metadata = json.loads((train_dir / "metadata.json").read_text(encoding="utf-8"))
        row = {
            "method": label,
            "seed": seed,
            "adapt_to_ready_s": boundary_s,
            "adapt_and_save_subprocess_s": adapt_wall_s,
            "reload_to_ready_s": ready_mono - reload_started_mono,
            "interstage_gap_s": reload_started_mono - (boundary_started_mono + adapt_wall_s),
            "gpu_soc_energy_wh": energy_wh,
            "mean_gpu_soc_power_w": energy_wh * 3600 / boundary_s,
            "peak_gpu_soc_power_w": power_summary["peak_gpu_soc_power_w"],
            "num_power_samples": sum(
                1 for sample in monitor.samples
                if float(sample["elapsed_s"]) <= ready_epoch - monitor._started
            ),
            "adapter_size_mib": metadata.get("adapter_size_mb", ""),
            "peak_process_cuda_mem_mib": metadata.get("peak_cuda_mem_mb", ""),
            "train_compute_s": metadata.get("train_step_time_s", ""),
            "adapter_checkpoint_s": metadata.get("checkpoint_time_s", ""),
            "ready_peak_cuda_allocated_mib": ready.get("peak_cuda_allocated_mib", ""),
            "boundary_started_epoch_s": boundary_started_epoch,
            "ready_epoch_s": ready_epoch,
        }
        rows.append(row)
        benchmark.write_csv(args.output / "per_seed.csv", rows)
        benchmark.atomic_json(run_dir / "result.json", row)
        print(json.dumps(row), flush=True)

    if args.dry_run:
        print("Dry run complete.")
        return
    summary = []
    numeric = [
        "adapt_to_ready_s", "adapt_and_save_subprocess_s", "reload_to_ready_s",
        "gpu_soc_energy_wh", "mean_gpu_soc_power_w", "peak_gpu_soc_power_w",
        "adapter_size_mib", "peak_process_cuda_mem_mib", "train_compute_s",
        "adapter_checkpoint_s", "ready_peak_cuda_allocated_mib",
    ]
    for label in LABELS.values():
        selected = [row for row in rows if row["method"] == label]
        if not selected:
            continue
        output = {"method": label, "num_seeds": len(selected)}
        for metric in numeric:
            values = [float(row[metric]) for row in selected if row.get(metric) not in (None, "")]
            output[f"{metric}_mean"] = statistics.fmean(values)
            output[f"{metric}_sample_std"] = statistics.stdev(values) if len(values) > 1 else ""
        summary.append(output)
    benchmark.write_csv(args.output / "summary.csv", summary)


if __name__ == "__main__":
    main()
