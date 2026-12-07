#!/usr/bin/env python3
"""Compile the final fixed-placement conservative bypass policy."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def block_index(block: str) -> int:
    return int(block.rsplit(".", 1)[1])


def build_policy(
    importance_path: Path,
    selection_path: Path,
    costs_path: Path,
    protected: set[str],
    min_count: int,
    threshold_override: float | None,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    importance = [r for r in read_csv(importance_path) if int(float(r.get("train_step", 0))) == 0]
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    lora = selection.get("selected_lora_blocks", selection.get("selected_blocks", []))
    lora = [f"transformer_blocks.{b}" if isinstance(b, int) else str(b) for b in lora]
    if not lora:
        raise ValueError("selection file contains no selected blocks")
    anchors = sorted({float(r["noise_ratio"]) for r in importance})
    blocks = sorted({r["block"] for r in importance}, key=block_index)
    unknown = (set(lora) | protected) - set(blocks)
    if unknown:
        raise ValueError(f"unknown protected/LoRA blocks: {sorted(unknown)}")
    eligible = [b for b in blocks if b not in set(lora) | protected]
    costs = {r["block"]: float(r["reported_gflops_saved"]) for r in read_csv(costs_path)}
    missing_costs = set(eligible) - set(costs)
    if missing_costs:
        raise ValueError(f"cost profile misses {sorted(missing_costs)}")

    scores: dict[float, dict[str, float]] = {}
    for anchor in anchors:
        rows = [r for r in importance if math.isclose(float(r["noise_ratio"]), anchor, abs_tol=1e-8)]
        raw = {
            r["block"]: max(0.0, float(r["normalized_grad_score"]))
            for r in rows if r["block"] in eligible
        }
        total = sum(raw.values())
        if set(raw) != set(eligible) or not math.isfinite(total) or total <= 0:
            raise ValueError(f"invalid eligible scores at noise anchor {anchor:g}")
        scores[anchor] = {block: value / total for block, value in raw.items()}

    b_ref = min(len(eligible), round(0.5 * (len(blocks) - len(lora))))
    reference_masks = {
        anchor: sorted(eligible, key=lambda b: (scores[anchor][b], block_index(b)))[:b_ref]
        for anchor in anchors
    }
    reference_cost = sum(
        sum(costs[b] for b in reference_masks[anchor]) for anchor in anchors
    ) / len(anchors)

    scans: list[dict[str, object]] = []
    masks_by_threshold: dict[float, dict[float, list[str]]] = {}
    for tick in range(200, 1201):
        threshold = tick / 10000
        masks: dict[float, list[str]] = {}
        valid = True
        reasons: list[str] = []
        for anchor in anchors:
            mask = sorted(
                [b for b in eligible if scores[anchor][b] <= threshold + 1e-15],
                key=lambda b: (scores[anchor][b], block_index(b)),
            )
            if len(mask) < min_count:
                mask = []
            if len(mask) > b_ref:
                valid = False
                reasons.append("count")
            masks[anchor] = mask
        counts = [len(masks[a]) for a in anchors]
        saved = sum(sum(costs[b] for b in masks[a]) for a in anchors) / len(anchors)
        if saved > reference_cost + 1e-12:
            valid = False
            reasons.append("compute")
        if len(set(counts)) == 1:
            valid = False
            reasons.append("constant_count")
        scans.append({
            "threshold": threshold, "valid": valid,
            "rejection_reason": "|".join(sorted(set(reasons))),
            "mean_bypass": sum(counts) / len(counts),
            "min_bypass": min(counts), "max_bypass": max(counts),
            "saved_gflops": saved, "reference_gflops": reference_cost,
            "gap_gflops": reference_cost - saved,
            "schedule": "|".join(str(value) for value in counts),
        })
        masks_by_threshold[threshold] = masks

    feasible = [row for row in scans if row["valid"]]
    if not feasible:
        raise ValueError("no feasible conservative global threshold")
    if threshold_override is None:
        chosen = min(feasible, key=lambda row: (float(row["gap_gflops"]), float(row["threshold"])))
    else:
        chosen = min(scans, key=lambda row: abs(float(row["threshold"]) - threshold_override))
        if not chosen["valid"] or not math.isclose(float(chosen["threshold"]), threshold_override, abs_tol=5e-5):
            raise ValueError(f"threshold override {threshold_override} is not feasible on the scan grid")
    threshold = float(chosen["threshold"])
    masks = masks_by_threshold[threshold]
    policy_rows = [{
        "threshold": threshold, "noise_ratio": anchor,
        "bypass_budget": len(masks[anchor]),
        "estimated_saved_gflops": sum(costs[b] for b in masks[anchor]),
        "skip_blocks": ";".join(masks[anchor]),
    } for anchor in anchors]
    report: dict[str, object] = {
        "version": "final_conservative_fixed_placement_v1",
        "threshold": threshold, "noise_anchors": anchors,
        "schedule": [len(masks[a]) for a in anchors],
        "masks": {str(a): masks[a] for a in anchors},
        "fixed_lora_blocks": lora, "eligible_blocks": eligible,
        "protected_blocks": sorted(set(lora) | protected), "b_ref": b_ref,
        "reference_saved_gflops": reference_cost,
        "selected_saved_gflops": float(chosen["saved_gflops"]),
        "rules": [
            "no mask clipping or padding", "per-anchor count <= B_ref",
            "saved compute <= target B8 reference", "nonconstant bypass counts",
        ],
        "sources": {
            "importance": str(importance_path.resolve()),
            "placement": str(selection_path.resolve()), "costs": str(costs_path.resolve()),
        },
    }
    return report, policy_rows, scans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--importance", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--costs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protected", action="append", default=["transformer_blocks.18"])
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--threshold-override", type=float, default=None)
    args = parser.parse_args()
    try:
        report, rows, scans = build_policy(
            args.importance, args.selection, args.costs, set(args.protected),
            args.min_count, args.threshold_override,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit(str(exc)) from exc
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "bypass_policy_by_noise.csv", rows)
    write_csv(args.output / "threshold_scan.csv", scans)
    (args.output / "policy.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
