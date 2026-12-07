#!/usr/bin/env python3
"""Measure the complete implemented calibration ledger on Jetson AGX Orin.

The ledger includes the initial six-anchor probe, the K in {3,5,8} screening
runs and validation, and the gradient-fidelity safety audit used to select a
noise-conditioned bypass schedule.  Every stage is measured from subprocess
launch through artifact creation on the combined GPU+SoC rail.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from run_dac_end_to_end_benchmark import PowerMonitor, write_csv


ROOT = Path(__file__).resolve().parent
NOISE = ["0.05", "0.2", "0.4", "0.6", "0.8", "0.95"]


def select_blocks(importance_csv: Path, output: Path) -> dict[int, Path]:
    rows = [
        row for row in csv.DictReader(importance_csv.open(newline="", encoding="utf-8"))
        if int(float(row["train_step"])) == 0
    ]
    scores = defaultdict(list)
    indices = {}
    for row in rows:
        scores[row["block"]].append(float(row["normalized_grad_score"]))
        indices[row["block"]] = int(row["block_index"])
    ranking = sorted(scores, key=lambda block: (-statistics.mean(scores[block]), indices[block]))
    paths = {}
    for budget in (3, 5, 8):
        selected = ranking[:budget]
        payload = {
            "model_id": "acceptee/DiT4SR",
            "base_model_id": "stabilityai/stable-diffusion-3.5-medium",
            "loss_mode": "official_flow",
            "target": "qv",
            "rank": 8,
            "alpha": 16,
            "topk_blocks": budget,
            "selection_policy": "mean normalized six-anchor gradient score",
            "source_importance_csv": str(importance_csv),
            "source_importance_step": 0,
            "selected_block_count": budget,
            "selected_blocks": selected,
            "selected_lora_blocks": selected,
        }
        path = output / "selection" / f"k{budget}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        paths[budget] = path
    write_csv(
        output / "selection" / "ranking.csv",
        [
            {
                "rank": rank,
                "block": block,
                "block_index": indices[block],
                "mean_normalized_gradient_score": statistics.mean(scores[block]),
            }
            for rank, block in enumerate(ranking, 1)
        ],
    )
    return paths


def measure_stage(name: str, command: list[str], expected: Path, output: Path, interval_ms: int, resume: bool) -> dict:
    marker = output / "stages" / f"{name}.json"
    if resume and marker.is_file() and expected.exists():
        return json.loads(marker.read_text(encoding="utf-8"))
    log_path = output / "logs" / f"{name}.log"
    power_path = output / "power" / f"{name}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    power_path.parent.mkdir(parents=True, exist_ok=True)
    monitor = PowerMonitor(power_path, interval_ms=interval_ms)
    print(f"[{name}] {shlex.join(command)}", flush=True)
    started = time.perf_counter()
    monitor.start()
    env = dict(os.environ, HF_HOME=".cache/huggingface", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    returncode = 1
    try:
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            returncode = process.wait()
    finally:
        wall = time.perf_counter() - started
        power = monitor.stop(wall)
    record = {
        "stage": name,
        "wall_s": wall,
        "returncode": returncode,
        "expected": str(expected),
        "command": command,
        **power,
    }
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(record, indent=2), encoding="utf-8")
    if returncode or not expected.exists():
        raise RuntimeError(f"Stage {name} failed; see {log_path}")
    return record


def train_command(python: str, output_dir: Path, selection: Path, steps: int) -> list[str]:
    return [
        python, "train_hf_dit4sr_all_lora_importance.py",
        "--model_id", "acceptee/DiT4SR", "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
        "--variant", "dit4sr_q", "--loss_mode", "official_flow",
        "--data_dir", "data/ucmerced/train_hr", "--output_dir", str(output_dir),
        "--image_size", "256", "--max_images", "0", "--sr_scale", "4", "--dtype", "bf16",
        "--target", "qv", "--rank", "8", "--alpha", "16",
        "--lora_selection", "metadata", "--lora_block_budget", str(json.loads(selection.read_text())["selected_block_count"]),
        "--lora_selection_file", str(selection), "--batch_size", "1", "--num_workers", "0",
        "--train_steps", str(steps), "--disable_profiling", "--train_noise_ratios", *NOISE,
        "--lr", "1e-5", "--grad_clip", "1.0", "--profile_seed", "2026",
        "--reset_seed_after_lora_injection", "--checkpoint_every", "0", "--log_every", "10", "--local_files_only",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default="python")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/dac_calibration_ledger"))
    parser.add_argument("--k_steps", type=int, default=250)
    parser.add_argument("--eval_batches", type=int, default=20)
    parser.add_argument("--interval_ms", type=int, default=100)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    probe_dir = out / "probe"
    probe_command = [
        args.python, "train_hf_dit4sr_all_lora_importance.py",
        "--model_id", "acceptee/DiT4SR", "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
        "--variant", "dit4sr_q", "--loss_mode", "official_flow",
        "--data_dir", "data/ucmerced/train_hr", "--output_dir", str(probe_dir),
        "--image_size", "256", "--max_images", "0", "--sr_scale", "4", "--dtype", "bf16",
        "--target", "qv", "--rank", "8", "--alpha", "16", "--lora_selection", "all",
        "--train_steps", "0", "--profile_steps", "0", "--profile_batches", "5",
        "--profile_noise_ratios", *NOISE, "--train_noise_ratios", *NOISE,
        "--batch_size", "1", "--num_workers", "0", "--seed", "42", "--profile_seed", "2026",
        "--checkpoint_every", "0", "--local_files_only",
    ]
    records = [measure_stage("probe", probe_command, probe_dir / "lora_importance_evolution.csv", out, args.interval_ms, args.resume)]
    selections = select_blocks(probe_dir / "lora_importance_evolution.csv", out)

    adapters = []
    for budget, selection in selections.items():
        run_dir = out / "k_screen" / f"k{budget}"
        records.append(measure_stage(f"k{budget}_train", train_command(args.python, run_dir, selection, args.k_steps), run_dir / "lora_adapter.pt", out, args.interval_ms, args.resume))
        adapters.extend(["--adapter", f"K{budget}={run_dir / 'lora_adapter.pt'}"])
    validation_dir = out / "k_validation"
    validation_command = [
        args.python, "eval_hf_dit4sr_lora_loss.py",
        "--model_id", "acceptee/DiT4SR", "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
        "--variant", "dit4sr_q", "--data_dir", "data/ucmerced/val_hr", "--output_dir", str(validation_dir),
        "--image_size", "256", "--max_images", "0", "--eval_batches", str(args.eval_batches),
        "--noise_ratios", *NOISE, "--eval_seed", "4242", "--target", "qv", "--rank", "8", "--alpha", "16",
        "--dtype", "bf16", "--sr_scale", "4", "--allow_sparse_adapter", "--exclude_image", "val_0418.png",
        "--local_files_only", *adapters,
    ]
    validation_csv = validation_dir / "official_flow_validation.csv"
    records.append(measure_stage("k_validation", validation_command, validation_csv, out, args.interval_ms, args.resume))
    validation_rows = list(csv.DictReader(validation_csv.open(newline="", encoding="utf-8")))
    mean_rows = [row for row in validation_rows if row["noise_ratio"] == "mean" and row["method"].startswith("K")]
    selected_k_row = min(mean_rows, key=lambda row: float(row["mean_flow_loss"]))
    monitoring_best_k = int(selected_k_row["method"][1:])
    # The paper configuration deploys K=8 after restoration/semantic quality
    # constraints.  Monitoring FlowMatch loss is logged as a diagnostic and is
    # not allowed to silently redefine the evaluated method.
    deployed_k = 8

    fixed_selection_path = Path("outputs/dit4sr_fixed_ucm_k8_policy/selection.json")
    fixed_selection = set(json.loads(fixed_selection_path.read_text(encoding="utf-8"))["selected_lora_blocks"])
    regenerated_k8 = set(json.loads(selections[8].read_text(encoding="utf-8"))["selected_lora_blocks"])

    fidelity_dir = out / "bypass_fidelity"
    fidelity_command = [
        args.python, "profile_dit4sr_bypass_gradient_fidelity.py",
        "--data_dir", "data/ucmerced/train_hr", "--output_dir", str(fidelity_dir),
        "--selection_file", str(selections[deployed_k]), "--importance_csv", str(probe_dir / "lora_importance_evolution.csv"),
        "--importance_step", "0", "--probe_batches", "5", "--noise_ratios", *NOISE,
        "--bypass_budgets", "0", "2", "4", "6", "8", "--blockskip_min_run", "2",
        "--blockskip_max_run", "4", "--blockskip_max_runs", "3", "--selection_criterion", "descent",
        "--min_cosine", "0.8", "--min_descent_retention", "0.5", "--seed", "42", "--eval_seed", "4242",
        "--dtype", "bf16", "--local_files_only",
    ]
    records.append(measure_stage("bypass_fidelity", fidelity_command, fidelity_dir / "recommended_bypass_schedule.csv", out, args.interval_ms, args.resume))

    write_csv(out / "stage_ledger.csv", records)
    total_wall = sum(float(record["wall_s"]) for record in records)
    energy_values = [record.get("gpu_soc_energy_wh", "") for record in records]
    energy_values = [float(value) for value in energy_values if value not in (None, "")]
    baseline_saving = 919.2354170259592 - 640.2450084037264
    summary = {
        "calibration_wall_s": total_wall,
        "calibration_gpu_soc_energy_wh": sum(energy_values) if len(energy_values) == len(records) else "",
        "num_measured_stages": len(records),
        "all_lora_minus_ours_s_per_adaptation": baseline_saving,
        "break_even_reuses": math.ceil(total_wall / baseline_saving),
        "monitoring_best_k": monitoring_best_k,
        "deployed_k_after_quality_constraints": deployed_k,
        "monitoring_best_k_mean_flow_loss": float(selected_k_row["mean_flow_loss"]),
        "regenerated_vs_recorded_k8_overlap": len(fixed_selection & regenerated_k8),
        "regenerated_vs_recorded_k8_jaccard": len(fixed_selection & regenerated_k8) / len(fixed_selection | regenerated_k8),
        "reuse_scope": "same backbone, adapter projections, target-domain protocol, noise anchors, and calibration definition",
    }
    write_csv(out / "summary.csv", [summary])
    (out / "protocol.json").write_text(json.dumps({
        "boundary": "subprocess launch through required output creation for every implemented calibration stage",
        "platform": "Jetson AGX Orin",
        "power_scope": "VDD_GPU_SOC combined rail",
        "stages": [record["stage"] for record in records],
        "k_candidates": [3, 5, 8],
        "k_training_steps": args.k_steps,
        "monitoring_best_k": monitoring_best_k,
        "deployed_k": deployed_k,
        "recorded_k8_selection": sorted(fixed_selection),
        "regenerated_k8_selection": sorted(regenerated_k8),
        "k_validation_batches_per_noise": args.eval_batches,
        "bypass_budgets": [0, 2, 4, 6, 8],
        "note": "This ledger measures the implemented gradient-fidelity safety calibration; it does not claim an unexecuted 15-threshold multi-stage quality search.",
    }, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
