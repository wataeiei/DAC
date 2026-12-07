#!/usr/bin/env python3
"""Create matched detector views for DOTA Formal v1 HR and SR outputs."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/dota_pilot_256_v1"
SR = ROOT / "outputs/dota_formal_v1/sr_test420/images"
DEST = ROOT / "outputs/dota_formal_v1/detector_views"
METHODS = (
    "HR", "Bicubic", "Base-DiT4SR",
    "All-LoRA-S42", "All-LoRA-S43", "All-LoRA-S44",
    "Ours-S42", "Ours-S43", "Ours-S44",
)
NAMES = (
    "plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
    "basketball-court", "ground-track-field", "harbor", "bridge",
    "large-vehicle", "small-vehicle", "helicopter", "roundabout",
    "soccer-ball-field", "swimming-pool",
)


def link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        if destination.resolve() == source.resolve():
            return
        destination.unlink()
    destination.symlink_to(source.resolve())


def index_images(directory: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(directory.glob("*.png")):
        result[path.stem] = path
        if "_" in path.stem and path.stem.split("_", 1)[0].isdigit():
            result[path.stem.split("_", 1)[1]] = path
    return result


def main() -> None:
    with (DATA / "test_manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 420:
        raise SystemExit(f"Expected 420 Formal-v1 test rows, found {len(rows)}")
    for method in METHODS:
        source = DATA / "test_hr" if method == "HR" else SR / method
        indexed = index_images(source)
        method_root = DEST / method
        for row in rows:
            filename = row["filename"]
            stem = Path(filename).stem
            if stem not in indexed:
                raise SystemExit(f"{method} is missing {filename}")
            link(indexed[stem], method_root / "images/test" / filename)
            link(
                DATA / "labels/test" / f"{stem}.txt",
                method_root / "labels/test" / f"{stem}.txt",
            )
        yaml = [
            f"path: {method_root.resolve()}",
            "train: images/test",
            "val: images/test",
            "names:",
        ] + [f"  {index}: {name}" for index, name in enumerate(NAMES)]
        (method_root / "dota_obb_test.yaml").write_text(
            "\n".join(yaml) + "\n", encoding="utf-8"
        )
        print(f"ready {method}: 420")


if __name__ == "__main__":
    main()
