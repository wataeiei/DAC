#!/usr/bin/env python3
"""Download/export the exact 1,680/420 UCM split and its 419-image clean view."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/ucmerced"))
    parser.add_argument("--dataset", default="blanchon/UC_Merced")
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-images", type=int, default=1680)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Refusing nonempty output: {args.output}")

    from datasets import load_dataset

    dataset = load_dataset(args.dataset, split=args.dataset_split)
    if len(dataset) != 2100:
        raise SystemExit(f"Expected 2,100 UCM images, found {len(dataset)}")
    indices = list(range(len(dataset)))
    random.Random(args.seed).shuffle(indices)
    split = {
        "train": indices[:args.train_images],
        "val": indices[args.train_images:],
        "seed": args.seed,
    }
    args.output.mkdir(parents=True)
    (args.output / "split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    for split_name in ("train", "val"):
        directory = args.output / f"{split_name}_hr"
        directory.mkdir()
        for position, source_index in enumerate(split[split_name]):
            image = dataset[int(source_index)]["image"].convert("RGB")
            image.save(directory / f"{split_name}_{position:04d}.png")

    root = Path(__file__).resolve().parent
    subprocess.run([
        sys.executable, str(root / "build_ucmerced_split_manifest.py"),
        "--data_root", str(args.output), "--dataset_name", args.dataset,
        "--dataset_split", args.dataset_split,
    ], check=True)
    clean = args.output / "val419_clean_hr"
    clean.mkdir()
    with (args.output / "val_eval_manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        source = args.output / "val_hr" / row["filename"]
        destination = clean / row["filename"]
        try:
            destination.symlink_to(source.resolve())
        except OSError:
            shutil.copy2(source, destination)
    print(
        f"UCM split ready: train={len(split['train'])}, val={len(split['val'])}, "
        f"clean_eval={len(rows)}"
    )


if __name__ == "__main__":
    main()
