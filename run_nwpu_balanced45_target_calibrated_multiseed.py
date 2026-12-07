#!/usr/bin/env python3
"""Train three NWPU seeds from the balanced 45-class target calibration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from run_dac_calibration_ledger import NOISE, measure_stage
from run_dac_end_to_end_benchmark import write_csv


CALIBRATION = Path(
    "outputs/cross_target_global_threshold_calibration/nwpu_resisc45_balanced45"
)
TRAIN_DIR = Path("data/nwpu_resisc45_main/train1680_balanced45_hr")


def load_schedule(calibration: Path) -> list[str]:
    policy = json.loads(
        (calibration / "threshold_policy/threshold_schedule.json").read_text(
            encoding="utf-8"
        )
    )
    tokens = policy["threshold_schedule"].split()
    if len(tokens) != len(NOISE):
        raise SystemExit(f"Expected {len(NOISE)} schedule entries, found {tokens}")
    return tokens


def train_command(
    python: str, seed: int, output_dir: Path, schedule: list[str],
    train_dir: Path, calibration: Path,
) -> list[str]:
    return [
        python, "train_hf_dit4sr_all_lora_importance.py",
        "--model_id", "acceptee/DiT4SR",
        "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
        "--variant", "dit4sr_q", "--loss_mode", "official_flow",
        "--data_dir", str(train_dir), "--output_dir", str(output_dir),
        "--image_size", "256", "--max_images", "0", "--sr_scale", "4",
        "--dtype", "bf16", "--target", "qv", "--rank", "8", "--alpha", "16",
        "--lora_selection", "metadata", "--lora_block_budget", "8",
        "--lora_selection_file", "outputs/dit4sr_fixed_ucm_k8_policy/selection.json",
        "--batch_size", "1", "--num_workers", "0", "--train_steps", "1000",
        "--disable_profiling", "--train_noise_ratios", *NOISE,
        "--lr", "1e-5", "--grad_clip", "1.0", "--seed", str(seed),
        "--profile_seed", "2026", "--checkpoint_every", "250", "--log_every", "10",
        "--blockskip_schedule", *schedule, "--blockskip_min_run", "1",
        "--blockskip_max_run", "24", "--blockskip_max_runs", "24",
        "--blockskip_importance_csv",
        str(calibration / "probe/lora_importance_evolution.csv"),
        "--blockskip_importance_step", "0", "--protect_selected_lora_blocks",
        "--blockskip_protected_blocks", "transformer_blocks.18", "--local_files_only",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python", default="python"
    )
    parser.add_argument(
        "--output_dir", type=Path,
        default=Path("outputs/dit4sr_nwpu_balanced45_target_calibrated_20261029"),
    )
    parser.add_argument("--train_dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--calibration", type=Path, default=CALIBRATION)
    parser.add_argument("--interval_ms", type=int, default=500)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    schedule = load_schedule(args.calibration)

    records: list[dict] = []
    summaries: list[dict] = []
    for seed in (42, 43, 44):
        run_dir = args.output_dir / f"seed{seed}"
        record = measure_stage(
            f"train_seed{seed}",
            train_command(
                args.python, seed, run_dir, schedule,
                args.train_dir, args.calibration,
            ),
            run_dir / "lora_adapter.pt", args.output_dir,
            args.interval_ms, args.resume,
        )
        records.append(record)
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        with (run_dir / "train_log.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        requested = [int(float(row["requested_skip_count"])) for row in rows]
        executed = [int(float(row["skipped_block_count"])) for row in rows]
        fallback = [int(float(row["fallback_blocks"])) for row in rows]
        forward_diff = [float(row["residual_forward_max_abs_diff"]) for row in rows]
        summaries.append({
            "seed": seed,
            "training_images": 1680,
            "training_classes": 45,
            "train_step_time_s": metadata["train_step_time_s"],
            "experiment_time_s": metadata["experiment_time_s"],
            "measured_wall_s": record["wall_s"],
            "gpu_soc_energy_wh": record.get("gpu_soc_energy_wh", ""),
            "peak_cuda_mem_mb": metadata["peak_cuda_mem_mb"],
            "adapter_size_mb": metadata["adapter_size_mb"],
            "mean_requested_bypass": sum(requested) / len(requested),
            "mean_executed_bypass": sum(executed) / len(executed),
            "requested_equals_executed": requested == executed,
            "total_fallback_blocks": sum(fallback),
            "max_forward_abs_diff": max(forward_diff),
            "schedule": "|".join(schedule),
            "adapter": str(run_dir / "lora_adapter.pt"),
        })
        write_csv(args.output_dir / "stage_ledger.csv", records)
        write_csv(args.output_dir / "multiseed_training_summary.csv", summaries)

    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
