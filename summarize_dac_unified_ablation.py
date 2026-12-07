#!/usr/bin/env python3
"""Summarize matched DiT4SR-Q/UCM ablation training and execution audits."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


NEW_METHODS = {
    "All-LoRA": "all_lora",
    "Uniform-Top8": "uniform_top8",
    "Grad-Top8": "grad_top8",
    "Controller-B0": "controller_b0",
    "Static-B8": "static_b8",
    "Dynamic-B8": "dynamic_b8",
    "Global-Tau": "global_tau",
    "Ours": "ours",
}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values):
    numbers = [float(value) for value in values]
    return statistics.mean(numbers), statistics.stdev(numbers) if len(numbers) > 1 else 0.0


def collect_new(root: Path, tag: str, expected_steps: int) -> list[dict]:
    rows = []
    for label, directory in NEW_METHODS.items():
        for seed in (42, 43, 44):
            run = root / tag / f"{directory}_seed{seed}"
            metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
            log = read_csv(run / "train_log.csv")
            if int(log[-1]["step"]) != expected_steps:
                raise SystemExit(f"Incomplete run: {run}")
            masks = {row.get("skipped_blocks", "") for row in log}
            rows.append(
                {
                    "method": label,
                    "seed": seed,
                    "train_time_s": metadata["train_step_time_s"],
                    "mean_step_time_ms": 1000 * metadata["mean_train_step_time_s"],
                    "peak_cuda_mib": metadata["peak_cuda_mem_mb"],
                    "adapter_mib": metadata["adapter_size_mb"],
                    "trainable_params": metadata["trainable_lora_params"],
                    "mean_skipped_blocks": statistics.mean(float(row["skipped_block_count"]) for row in log),
                    "unique_masks": len(masks),
                    "fallback_steps": sum(int(float(row.get("fallback_blocks", 0) or 0)) > 0 for row in log),
                    "max_forward_abs_diff": max(float(row.get("residual_forward_max_abs_diff", 0) or 0) for row in log),
                    "source": str(run),
                }
            )
    return rows


def collect_existing() -> list[dict]:
    rows = []
    for row in read_csv(Path("paper_results/dit4sr_uniform_grad_multiseed/per_seed_results.csv")):
        rows.append(
            {
                "method": row["method"],
                "seed": int(row["seed"]),
                "train_time_s": float(row["train_time_s"]),
                "mean_step_time_ms": float(row["train_time_s"]),
                "peak_cuda_mib": float(row["peak_train_memory_mib"]),
                "adapter_mib": float(row["adapter_size_mib"]),
                "trainable_params": int(float(row["trainable_lora_params"])),
                "mean_skipped_blocks": 0.0,
                "unique_masks": 1,
                "fallback_steps": 0,
                "max_forward_abs_diff": 0.0,
                "source": "paper_results/dit4sr_uniform_grad_multiseed/per_seed_results.csv",
            }
        )
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    result = []
    order = ["All-LoRA", "Uniform-Top8", "Grad-Top8", "Controller-B0", "Static-B8", "Dynamic-B8", "Global-Tau", "Ours"]
    for method in order:
        values = [row for row in rows if row["method"] == method]
        if not values:
            continue
        record = {"method": method, "num_seeds": len(values)}
        for key in (
            "train_time_s", "mean_step_time_ms", "peak_cuda_mib", "adapter_mib",
            "trainable_params", "mean_skipped_blocks", "unique_masks",
        ):
            mean, std = mean_std(row[key] for row in values)
            record[f"{key}_mean"] = mean
            record[f"{key}_sample_std"] = std
        record["fallback_steps_total"] = sum(int(row["fallback_steps"]) for row in values)
        record["max_forward_abs_diff"] = max(float(row["max_forward_abs_diff"]) for row in values)
        result.append(record)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/dac_unified_ablation"))
    parser.add_argument("--tag", default="full1000")
    parser.add_argument("--expected_steps", type=int, default=1000)
    parser.add_argument("--output_dir", type=Path, default=Path("paper_results/dac_unified_ablation"))
    args = parser.parse_args()
    per_seed = collect_new(args.root, args.tag, args.expected_steps)
    summary = aggregate(per_seed)
    write_csv(args.output_dir / "training_per_seed.csv", per_seed)
    write_csv(args.output_dir / "training_mean_std.csv", summary)
    protocol = {
        "new_run_root": str(args.root / args.tag),
        "new_methods": list(NEW_METHODS),
        "reused_methods": [],
        "common_protocol": {
            "backbone": "DiT4SR-Q (24 blocks)",
            "dataset": "UCM training split",
            "steps": args.expected_steps,
            "seeds": [42, 43, 44],
            "precision": "BF16",
            "optimizer": "AdamW, lr=1e-5",
            "batch_size": 1,
            "noise_anchors": [0.05, 0.2, 0.4, 0.6, 0.8, 0.95],
            "timing": "CUDA-synchronized sum of training steps; profiling and checkpoint I/O excluded",
        },
        "warning": "Quality values are maintained in their dedicated full-image summaries and must be joined only after checking the exact policy schedule.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
