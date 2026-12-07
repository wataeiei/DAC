#!/usr/bin/env python3
"""Build the frozen v1.3 policy for a new backbone/target pair."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def index(block: str) -> int:
    return int(block.rsplit(".", 1)[1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--importance", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--score-key", default="normalized_grad_score")
    p.add_argument("--costs", type=Path)
    p.add_argument("--protected", action="append", default=[])
    p.add_argument("--min-count", type=int, default=2)
    args = p.parse_args()

    rows = read_csv(args.importance)
    if not rows:
        raise SystemExit("empty importance file")
    anchors = sorted({float(r["noise_ratio"]) for r in rows})
    blocks = sorted({r["block"] for r in rows}, key=index)
    by_anchor: dict[float, dict[str, float]] = {}
    for anchor in anchors:
        q = [r for r in rows if math.isclose(float(r["noise_ratio"]), anchor, abs_tol=1e-8)]
        values = {r["block"]: max(0.0, float(r[args.score_key])) for r in q}
        total = sum(values.values())
        if set(values) != set(blocks) or total <= 0 or not math.isfinite(total):
            raise SystemExit(f"invalid importance coverage at {anchor:g}")
        by_anchor[anchor] = {b: values[b] / total for b in blocks}

    aggregate = {b: sum(by_anchor[a][b] for a in anchors) / len(anchors) for b in blocks}
    ranked = sorted(blocks, key=lambda b: (-aggregate[b], index(b)))
    lora = ranked[: args.k]
    protected = set(args.protected)
    unknown = protected - set(blocks)
    if unknown:
        raise SystemExit(f"unknown protected blocks: {sorted(unknown)}")
    eligible = [b for b in blocks if b not in set(lora) | protected]
    if not eligible:
        raise SystemExit("empty eligible set")

    costs = {b: 1.0 for b in blocks}
    cost_source = "equal per-block analytical cost (homogeneous Transformer blocks)"
    if args.costs:
        cost_rows = read_csv(args.costs)
        costs = {r["block"]: float(r["reported_gflops_saved"]) for r in cost_rows}
        missing = set(eligible) - set(costs)
        if missing:
            raise SystemExit(f"cost profile misses {sorted(missing)}")
        cost_source = str(args.costs.resolve())
    if any(not math.isfinite(costs[b]) or costs[b] <= 0 for b in eligible):
        raise SystemExit("eligible costs must be finite and positive")

    q_eligible: dict[float, dict[str, float]] = {}
    for anchor in anchors:
        total = sum(by_anchor[anchor][b] for b in eligible)
        q_eligible[anchor] = {b: by_anchor[anchor][b] / total for b in eligible}

    b_ref = min(len(eligible), round(0.5 * (len(blocks) - args.k)))
    reference_masks = {
        a: sorted(eligible, key=lambda b: (q_eligible[a][b], index(b)))[:b_ref]
        for a in anchors
    }
    reference_cost = sum(sum(costs[b] for b in reference_masks[a]) for a in anchors) / len(anchors)

    scans = []
    policies: dict[float, dict[float, list[str]]] = {}
    for tick in range(200, 1201):
        tau = tick / 10000
        masks = {}
        valid = True
        for anchor in anchors:
            selected = sorted(
                [b for b in eligible if q_eligible[anchor][b] <= tau + 1e-15],
                key=lambda b: (q_eligible[anchor][b], index(b)),
            )
            if len(selected) < args.min_count:
                selected = []
            if len(selected) > b_ref:
                valid = False
            masks[anchor] = selected
        counts = [len(masks[a]) for a in anchors]
        saved = sum(sum(costs[b] for b in masks[a]) for a in anchors) / len(anchors)
        if saved > reference_cost + 1e-12 or len(set(counts)) == 1:
            valid = False
        scans.append({
            "threshold": tau, "valid": valid, "mean_bypass": sum(counts) / len(counts),
            "min_bypass": min(counts), "max_bypass": max(counts),
            "saved_cost": saved, "reference_cost": reference_cost,
            "gap": reference_cost - saved,
            "schedule": "|".join(str(x) for x in counts),
        })
        policies[tau] = masks
    feasible = [r for r in scans if r["valid"]]
    if not feasible:
        raise SystemExit("no feasible global threshold")
    chosen = min(feasible, key=lambda r: (r["gap"], r["threshold"]))
    tau = float(chosen["threshold"])
    masks = policies[tau]

    args.output.mkdir(parents=True, exist_ok=True)
    selection = {
        "algorithm": "frozen_policy_v1.3",
        "selected_k": args.k,
        "selected_lora_blocks": lora,
        "selected_blocks": lora,
        "aggregate_scores": {b: aggregate[b] for b in blocks},
        "importance_csv": str(args.importance.resolve()),
    }
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    policy_rows = []
    for anchor in anchors:
        selected = masks[anchor]
        policy_rows.append({
            "threshold": tau, "noise_ratio": anchor, "bypass_budget": len(selected),
            "estimated_saved_cost": sum(costs[b] for b in selected),
            "max_selected_score_share": max((q_eligible[anchor][b] for b in selected), default=0.0),
            "skip_blocks": ";".join(selected),
        })
    write_csv(args.output / "bypass_policy_by_noise.csv", policy_rows)
    write_csv(args.output / "threshold_scan.csv", scans)
    report = {
        "version": "v1.3", "num_blocks": len(blocks), "k": args.k,
        "lora_blocks": lora, "eligible_blocks": eligible, "protected_blocks": sorted(protected),
        "b_ref_ratio": 0.5, "b_ref": b_ref, "threshold": tau,
        "schedule": [len(masks[a]) for a in anchors],
        "reference_saved_cost": reference_cost, "selected_saved_cost": chosen["saved_cost"],
        "cost_source": cost_source, "noise_anchors": anchors,
        "rules": ["no mask clipping", "no mask padding", "per-anchor count <= B_ref",
                  "selected cost <= target reference", "nonconstant bypass counts"],
    }
    (args.output / "policy.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
