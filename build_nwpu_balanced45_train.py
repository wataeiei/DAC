#!/usr/bin/env python3
"""Materialize the balanced, test-disjoint NWPU 1,680-image SR training set."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data/nwpu_resisc45_main/classifier1680_manifest.csv"
TEST_MANIFEST = ROOT / "data/nwpu_resisc45_main/test420_manifest.csv"
OUTPUT = ROOT / "data/nwpu_resisc45_main/train1680_balanced45_hr"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    rows = read_rows(MANIFEST)
    test_rows = read_rows(TEST_MANIFEST)
    if len(rows) != 1680:
        raise SystemExit(f"Expected 1680 training rows, found {len(rows)}")
    counts = Counter(row["class_name"] for row in rows)
    if len(counts) != 45 or max(counts.values()) - min(counts.values()) > 1:
        raise SystemExit(f"Training manifest is not balanced across 45 classes: {counts}")
    overlap = {row["pixel_sha256"] for row in rows} & {
        row["pixel_sha256"] for row in test_rows
    }
    if overlap:
        raise SystemExit(f"Training/test SHA-256 overlap: {len(overlap)}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    expected: set[Path] = set()
    for row in rows:
        source = Path(row["relative_path"])
        if not source.is_file():
            raise SystemExit(f"Missing source image: {source}")
        destination = OUTPUT / row["class_name"] / row["filename"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected.add(destination)
        if destination.is_symlink() and destination.resolve() == source.resolve():
            continue
        if destination.exists() or destination.is_symlink():
            destination.unlink()
        os.symlink(source, destination)

    actual = {path for path in OUTPUT.rglob("*") if path.is_file()}
    unexpected = actual - expected
    if unexpected:
        raise SystemExit(f"Unexpected files already present in output: {len(unexpected)}")
    protocol = {
        "source_manifest": str(MANIFEST.relative_to(ROOT)),
        "test_manifest": str(TEST_MANIFEST.relative_to(ROOT)),
        "images": len(rows),
        "classes": len(counts),
        "per_class_min": min(counts.values()),
        "per_class_max": max(counts.values()),
        "pixel_sha256_overlap_with_test420": 0,
        "layout": "class subdirectories containing symbolic links to immutable source images",
        "class_counts": dict(sorted(counts.items())),
    }
    (OUTPUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    main()
