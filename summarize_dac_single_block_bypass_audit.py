#!/usr/bin/env python3
"""Relate importance scores to short-run single-block-bypass loss changes."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import kendalltau, spearmanr


def read(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--importance_csv", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    score_values = defaultdict(list)
    for row in read(args.importance_csv):
        if int(float(row["train_step"])) == 0:
            score_values[int(row["block_index"])].append(float(row["normalized_grad_score"]))
    scores = {index: statistics.mean(values) for index, values in score_values.items()}
    validation = read(args.root / "validation" / "official_flow_validation.csv")
    mean_loss = {
        row["method"]: float(row["mean_flow_loss"])
        for row in validation if row["noise_ratio"] == "mean"
    }
    baseline = mean_loss["B0"]
    rows = []
    for method, loss in mean_loss.items():
        if not method.startswith("Block"):
            continue
        index = int(method.removeprefix("Block"))
        log = read(args.root / f"train_block{index}" / "train_log.csv")
        rows.append({
            "block": f"transformer_blocks.{index}", "block_index": index,
            "mean_importance_score": scores[index],
            "monitoring_flow_loss": loss,
            "delta_flow_loss_vs_b0": loss - baseline,
            "mean_train_step_ms": 1000 * statistics.mean(float(row["train_step_time_s"]) for row in log),
        })
    rows.sort(key=lambda row: row["block_index"])
    write(args.output_dir / "per_block.csv", rows)
    x = [row["mean_importance_score"] for row in rows]
    y = [row["delta_flow_loss_vs_b0"] for row in rows]
    correlations = []
    for name, fn in (("Spearman", spearmanr), ("Kendall", kendalltau)):
        result = fn(x, y)
        coefficient = getattr(result, "statistic", getattr(result, "correlation", result[0]))
        correlations.append({
            "test": name, "coefficient": float(coefficient),
            "p_value": float(result.pvalue), "num_blocks": len(rows),
            "b0_monitoring_flow_loss": baseline,
        })
    write(args.output_dir / "correlations.csv", correlations)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "protocol.json").write_text(json.dumps({
        "definition": "Each eligible frozen block is bypassed alone during a common 20-step adaptation; adapters are evaluated by common six-anchor monitoring FlowMatch loss.",
        "baseline": "same placement and controller with zero bypass",
        "scope": "short-run objective audit, not final SR quality",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
