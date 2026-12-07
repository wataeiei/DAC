#!/usr/bin/env python3
"""Measure same-backbone target-score and global-threshold recalibration.

The UCM-selected K=8 LoRA placement is retained.  For each target dataset,
the script collects fresh six-anchor gradient scores and selects one global
importance threshold whose expected saved compute is closest to static B8.
Formal adaptation and evaluation are intentionally outside this ledger.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from run_dac_calibration_ledger import NOISE, measure_stage
from run_dac_end_to_end_benchmark import write_csv


def threshold_grid() -> list[str]:
    return [f"{value / 10000:.4f}" for value in range(200, 1201)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--train_dir", required=True)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--selection_file",
        type=Path,
        default=Path("outputs/dit4sr_fixed_ucm_k8_policy/selection.json"),
    )
    parser.add_argument(
        "--cost_csv",
        type=Path,
        default=Path(
            "outputs/dit4sr_aid2520_threshold_bypass_cost_profile_v1/"
            "block_backward_costs.csv"
        ),
    )
    parser.add_argument(
        "--python",
        default="python",
    )
    parser.add_argument("--interval_ms", type=int, default=100)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    selection = json.loads(args.selection_file.read_text(encoding="utf-8"))
    retained = selection.get("selected_lora_blocks", selection.get("selected_blocks", []))
    if len(retained) != 8:
        raise SystemExit(f"Expected retained K=8 placement, found {len(retained)} blocks")
    if not args.cost_csv.is_file():
        raise SystemExit(f"Missing same-backbone block-cost profile: {args.cost_csv}")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    probe_dir = out / "probe"
    policy_dir = out / "threshold_policy"

    common = [
        "--model_id", "acceptee/DiT4SR",
        "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
        "--variant", "dit4sr_q", "--loss_mode", "official_flow",
        "--image_size", "256", "--max_images", str(args.max_images), "--sr_scale", "4",
        "--dtype", "bf16", "--target", "qv", "--rank", "8", "--alpha", "16",
        "--batch_size", "1", "--num_workers", "0", "--local_files_only",
    ]
    probe_cmd = [
        args.python, "train_hf_dit4sr_all_lora_importance.py", *common,
        "--data_dir", args.train_dir, "--output_dir", str(probe_dir),
        "--lora_selection", "all", "--train_steps", "0", "--profile_steps", "0",
        "--profile_batches", "5", "--profile_noise_ratios", *NOISE,
        "--train_noise_ratios", *NOISE, "--seed", "42", "--profile_seed", "2026",
        "--checkpoint_every", "0",
    ]
    records = [
        measure_stage(
            "target_probe", probe_cmd,
            probe_dir / "lora_importance_evolution.csv",
            out, args.interval_ms, args.resume,
        )
    ]

    threshold_cmd = [
        args.python, "build_threshold_bypass_schedule.py",
        "--importance_csv", str(probe_dir / "lora_importance_evolution.csv"),
        "--importance_step", "0", "--cost_csv", str(args.cost_csv),
        "--selection_file", str(args.selection_file),
        "--protected_block", "transformer_blocks.18",
        "--thresholds", *threshold_grid(), "--target_budget", "8",
        "--min_count", "2", "--max_count", "12", "--min_run", "1",
        "--max_run", "24", "--max_runs", "24", "--output_dir", str(policy_dir),
    ]
    records.append(
        measure_stage(
            "global_threshold", threshold_cmd,
            policy_dir / "threshold_schedule.json",
            out, args.interval_ms, args.resume,
        )
    )

    policy = json.loads(
        (policy_dir / "threshold_schedule.json").read_text(encoding="utf-8")
    )
    write_csv(out / "stage_ledger.csv", records)
    energies = [record.get("gpu_soc_energy_wh", "") for record in records]
    measured = [float(value) for value in energies if value not in (None, "")]
    summary = {
        "target": args.target,
        "train_dir": args.train_dir,
        "max_images": args.max_images,
        "retained_k": 8,
        "retained_locations": "|".join(retained),
        "probe_batches_per_anchor": 5,
        "noise_anchors": "|".join(NOISE),
        "chosen_global_threshold": policy["chosen_threshold"],
        "selected_bypass_schedule": policy["threshold_schedule"],
        "target_saved_gflops_per_step": policy["target_saved_gflops_per_step"],
        "threshold_saved_gflops_per_step": policy["threshold_saved_gflops_per_step"],
        "difference_vs_fixed_b8_pct": policy["difference_vs_fixed_b8_pct"],
        "recalibration_wall_s": sum(float(row["wall_s"]) for row in records),
        "recalibration_gpu_soc_energy_wh": (
            sum(measured) if len(measured) == len(records) else ""
        ),
        "boundary": "fresh target gradient probe + CPU global-threshold scan",
    }
    write_csv(out / "summary.csv", [summary])
    (out / "protocol.json").write_text(
        json.dumps(
            {
                "target": args.target,
                "source_placement": str(args.selection_file),
                "same_backbone_cost_profile": str(args.cost_csv),
                "target_train": args.train_dir,
                "max_images": args.max_images,
                "threshold_grid": {"start": 0.02, "stop": 0.12, "step": 0.0001},
                "target_compute_reference": "static B8 expected saved GFLOPs",
                "protected_blocks": retained + ["transformer_blocks.18"],
                "excludes": [
                    "K search", "placement search", "formal 1000-step adaptation",
                    "validation", "test evaluation", "paired-gradient audit",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
