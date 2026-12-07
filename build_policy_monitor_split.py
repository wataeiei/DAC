#!/usr/bin/env python3
"""Build a deterministic stratified fit/monitor split from a training manifest."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"Empty manifest: {path}")
    required = {"class_name", "filename", "relative_path"}
    missing = required - set(rows[0])
    if missing:
        raise SystemExit(f"Manifest lacks required columns: {sorted(missing)}")
    rows = [
        row for row in rows
        if row.get("exclude_from_eval", "false").strip().lower() != "true"
    ]
    return rows


def write_rows(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def quotas_by_largest_remainder(
    counts: Counter[str], monitor_size: int
) -> dict[str, int]:
    total = sum(counts.values())
    exact = {name: monitor_size * count / total for name, count in counts.items()}
    quotas = {name: math.floor(value) for name, value in exact.items()}
    remaining = monitor_size - sum(quotas.values())
    order = sorted(counts, key=lambda name: (-(exact[name] - quotas[name]), name))
    for name in order[:remaining]:
        quotas[name] += 1
    if sum(quotas.values()) != monitor_size:
        raise AssertionError("Monitor quotas do not sum to the requested size")
    if any(quotas[name] >= counts[name] for name in counts):
        raise SystemExit("A class has no sample left for fitting")
    return quotas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_manifest", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--monitor_size", type=int, default=180)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rows = read_rows(args.input_manifest)
    if args.monitor_size <= 0 or args.monitor_size >= len(rows):
        raise SystemExit("monitor_size must be between zero and the pool size")
    fields = list(rows[0])
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["class_name"]].append(row)
    counts = Counter({name: len(items) for name, items in grouped.items()})
    quotas = quotas_by_largest_remainder(counts, args.monitor_size)

    rng = random.Random(args.seed)
    fit, monitor = [], []
    for name in sorted(grouped):
        items = list(grouped[name])
        rng.shuffle(items)
        monitor.extend(items[: quotas[name]])
        fit.extend(items[quotas[name] :])
    rng.shuffle(fit)
    rng.shuffle(monitor)

    fit_hashes = {row.get("pixel_sha256", "") for row in fit} - {""}
    monitor_hashes = {row.get("pixel_sha256", "") for row in monitor} - {""}
    overlap = sorted(fit_hashes & monitor_hashes)
    if overlap:
        raise SystemExit(f"Pixel-hash overlap between fit and monitor: {len(overlap)}")

    output = args.output_dir
    write_rows(output / "fit1500_manifest.csv", fit, fields)
    write_rows(output / "monitor180_manifest.csv", monitor, fields)
    summary = {
        "dataset": args.dataset,
        "source_manifest": str(args.input_manifest),
        "seed": args.seed,
        "partition_method": "class-stratified largest remainder; per-class and global deterministic shuffle",
        "pool_images": len(rows),
        "fit_images": len(fit),
        "monitor_images": len(monitor),
        "num_classes": len(grouped),
        "fit_monitor_pixel_hash_overlap": len(overlap),
        "pool_class_counts": dict(sorted(counts.items())),
        "monitor_class_quotas": dict(sorted(quotas.items())),
        "fit_class_counts": dict(sorted(Counter(row["class_name"] for row in fit).items())),
        "monitor_class_counts": dict(sorted(Counter(row["class_name"] for row in monitor).items())),
    }
    (output / "split_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{args.dataset}: fit={len(fit)} monitor={len(monitor)} "
        f"classes={len(grouped)} overlap={len(overlap)}"
    )


if __name__ == "__main__":
    main()
