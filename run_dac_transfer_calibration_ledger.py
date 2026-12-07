#!/usr/bin/env python3
"""Measure target-domain recalibration when LoRA locations are transferred.

The backbone, adapted projections, K=8 budget, and source-selected adapter
locations are retained.  The target domain pays only for a fresh
condition-score probe and the paired-gradient bypass-safety audit.  Formal
1,000-step adaptation is outside this calibration boundary.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path

from run_dac_calibration_ledger import NOISE, measure_stage
from run_dac_end_to_end_benchmark import write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default="python")
    parser.add_argument("--train_dir", default="data/aid2520/train_hr")
    parser.add_argument("--selection_file", type=Path, default=Path("outputs/dit4sr_fixed_ucm_k8_policy/selection.json"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/dac_transfer_calibration_ledger/aid_from_ucm_k8"))
    parser.add_argument("--paper_output_dir", type=Path, default=Path("paper_results/dac_transfer_calibration"))
    parser.add_argument("--interval_ms", type=int, default=100)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    selection = json.loads(args.selection_file.read_text(encoding="utf-8"))
    if int(selection["selected_block_count"]) != 8:
        raise SystemExit("The transfer audit expects a retained K=8 placement")

    common = [
        "--model_id", "acceptee/DiT4SR", "--base_model_id", "stabilityai/stable-diffusion-3.5-medium",
        "--variant", "dit4sr_q", "--loss_mode", "official_flow", "--image_size", "256",
        "--max_images", "0", "--sr_scale", "4", "--dtype", "bf16", "--target", "qv",
        "--rank", "8", "--alpha", "16", "--batch_size", "1", "--num_workers", "0",
        "--local_files_only",
    ]
    records = []

    probe_dir = out / "probe"
    probe_cmd = [
        args.python, "train_hf_dit4sr_all_lora_importance.py", *common,
        "--data_dir", args.train_dir, "--output_dir", str(probe_dir), "--lora_selection", "all",
        "--train_steps", "0", "--profile_steps", "0", "--profile_batches", "5",
        "--profile_noise_ratios", *NOISE, "--train_noise_ratios", *NOISE,
        "--seed", "42", "--profile_seed", "2026", "--checkpoint_every", "0",
    ]
    records.append(measure_stage("target_probe", probe_cmd, probe_dir / "lora_importance_evolution.csv", out, args.interval_ms, args.resume))

    fidelity_dir = out / "bypass_fidelity"
    fidelity_cmd = [
        args.python, "profile_dit4sr_bypass_gradient_fidelity.py", "--data_dir", args.train_dir,
        "--output_dir", str(fidelity_dir), "--selection_file", str(args.selection_file),
        "--importance_csv", str(probe_dir / "lora_importance_evolution.csv"), "--importance_step", "0",
        "--probe_batches", "5", "--noise_ratios", *NOISE, "--bypass_budgets", "0", "2", "4", "6", "8",
        "--blockskip_min_run", "2", "--blockskip_max_run", "4", "--blockskip_max_runs", "3",
        "--selection_criterion", "descent", "--min_cosine", "0.8", "--min_descent_retention", "0.5",
        "--seed", "42", "--eval_seed", "4242", "--dtype", "bf16", "--local_files_only",
    ]
    schedule_csv = fidelity_dir / "recommended_bypass_schedule.csv"
    records.append(measure_stage("bypass_fidelity", fidelity_cmd, schedule_csv, out, args.interval_ms, args.resume))

    write_csv(out / "stage_ledger.csv", records)
    total_wall = sum(float(row["wall_s"]) for row in records)
    energies = [row.get("gpu_soc_energy_wh", "") for row in records]
    measured_energies = [float(value) for value in energies if value not in (None, "")]
    target_saving = 978.2 - 630.8
    schedule = [row for row in csv.DictReader(schedule_csv.open(newline="", encoding="utf-8"))]
    summary = {
        "transfer_calibration_wall_s": total_wall,
        "transfer_calibration_gpu_soc_energy_wh": sum(measured_energies) if len(measured_energies) == len(records) else "",
        "num_measured_stages": len(records),
        "formal_adaptation_saving_reference_s": target_saving,
        "break_even_reuses": math.ceil(total_wall / target_saving),
        "retained_k": 8,
        "retained_locations": "|".join(selection["selected_lora_blocks"]),
        "selected_bypass_schedule": "|".join(
            f"{row['noise_ratio']}:{row['recommended_bypass_budget']}" for row in schedule
        ),
        "boundary": "target gradient probe + paired-gradient bypass-safety audit",
    }
    summary_path = out / "summary.csv"
    protocol_path = out / "protocol.json"
    write_csv(summary_path, [summary])
    protocol_path.write_text(json.dumps({
        "source_policy": str(args.selection_file), "target_train": args.train_dir,
        "excludes": ["K search", "placement search", "formal 1000-step adaptation", "test-set evaluation"],
    }, indent=2), encoding="utf-8")
    args.paper_output_dir.mkdir(parents=True, exist_ok=True)
    for source in (out / "stage_ledger.csv", summary_path, protocol_path, schedule_csv):
        shutil.copy2(source, args.paper_output_dir / source.name)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
