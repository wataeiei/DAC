#!/usr/bin/env python3
"""Build the audited DOTA Formal v1 target-centred 256-pixel protocol.

The original Formal-v1 builder is not present on this machine. This
reconstruction follows the frozen protocol and records every otherwise
implicit choice in summary.json so a different build cannot be mixed in.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
CLASSES = [
    "plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
    "basketball-court", "ground-track-field", "harbor", "bridge",
    "large-vehicle", "small-vehicle", "helicopter", "roundabout",
    "soccer-ball-field", "swimming-pool",
]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASSES)}
TARGETS = ("plane", "ship", "small-vehicle")
SIZE_NAMES = ("small", "medium", "large")


@dataclass(frozen=True)
class Obj:
    parent: str
    index: int
    cls: str
    points: tuple[float, ...]
    area: float


@dataclass(frozen=True)
class Candidate:
    split: str
    parent: str
    object_index: int
    target_class: str
    size_group: str
    crop_left: int
    crop_top: int
    target_iof: float

    @property
    def stratum(self) -> str:
        return f"{self.target_class}/{self.size_group}"


def polygon_area(points: np.ndarray) -> float:
    return float(abs(cv2.contourArea(points.astype(np.float32))))


def intersection_iof(points: np.ndarray, left: int, top: int, size: int) -> float:
    rect = np.array(
        [[left, top], [left + size, top], [left + size, top + size], [left, top + size]],
        dtype=np.float32,
    )
    area = polygon_area(points)
    if area <= 0:
        return 0.0
    inter_area, _ = cv2.intersectConvexConvex(points.astype(np.float32), rect)
    return float(inter_area / area)


def parse_objects(label_path: Path) -> list[Obj]:
    objects: list[Obj] = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 10 or parts[8] not in CLASS_TO_ID:
            continue
        try:
            coords = tuple(float(value) for value in parts[:8])
        except ValueError:
            continue
        points = np.asarray(coords, dtype=np.float32).reshape(4, 2)
        area = polygon_area(points)
        if area > 0:
            objects.append(Obj(label_path.stem, len(objects), parts[8], coords, area))
    return objects


def image_path(raw: Path, split: str, parent: str) -> Path:
    matches = list((raw / "images" / split).glob(parent + ".*"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one image for {split}/{parent}, found {matches}")
    return matches[0]


def load_split(raw: Path, split: str) -> tuple[dict[str, list[Obj]], dict[str, tuple[int, int]]]:
    objects: dict[str, list[Obj]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    labels = raw / "labels" / f"{split}_original"
    for label_path in sorted(labels.glob("*.txt")):
        parent = label_path.stem
        parsed = parse_objects(label_path)
        if not parsed:
            continue
        objects[parent] = parsed
        with Image.open(image_path(raw, split, parent)) as image:
            sizes[parent] = image.size
    return objects, sizes


def tertile_thresholds(train_objects: dict[str, list[Obj]]) -> dict[str, tuple[float, float]]:
    result: dict[str, tuple[float, float]] = {}
    for cls in TARGETS:
        areas = np.asarray(
            [obj.area for values in train_objects.values() for obj in values if obj.cls == cls],
            dtype=np.float64,
        )
        q1, q2 = np.quantile(areas, [1.0 / 3.0, 2.0 / 3.0])
        result[cls] = (float(q1), float(q2))
    return result


def size_group(obj: Obj, thresholds: dict[str, tuple[float, float]]) -> str:
    q1, q2 = thresholds[obj.cls]
    if obj.area <= q1:
        return "small"
    if obj.area <= q2:
        return "medium"
    return "large"


def candidate_for(
    split: str,
    obj: Obj,
    image_size: tuple[int, int],
    thresholds: dict[str, tuple[float, float]],
    seed: int,
    crop_size: int,
    jitter: int,
    min_iof: float,
) -> Candidate | None:
    width, height = image_size
    if width < crop_size or height < crop_size:
        return None
    points = np.asarray(obj.points, dtype=np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    digest = hashlib.sha256(f"{seed}:{split}:{obj.parent}:{obj.index}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    offsets = [(rng.randint(-jitter, jitter), rng.randint(-jitter, jitter)) for _ in range(32)]
    offsets.append((0, 0))
    best: tuple[float, int, int] | None = None
    for dx, dy in offsets:
        left = int(round(float(center[0]) + dx - crop_size / 2))
        top = int(round(float(center[1]) + dy - crop_size / 2))
        left = max(0, min(left, width - crop_size))
        top = max(0, min(top, height - crop_size))
        iof = intersection_iof(points, left, top, crop_size)
        if best is None or iof > best[0]:
            best = (iof, left, top)
        if iof >= min_iof:
            return Candidate(
                split, obj.parent, obj.index, obj.cls, size_group(obj, thresholds),
                left, top, iof,
            )
    if best and best[0] >= min_iof:
        return Candidate(
            split, obj.parent, obj.index, obj.cls, size_group(obj, thresholds),
            best[1], best[2], best[0],
        )
    return None


def build_candidates(
    split: str,
    objects: dict[str, list[Obj]],
    sizes: dict[str, tuple[int, int]],
    thresholds: dict[str, tuple[float, float]],
    seed: int,
    crop_size: int,
    jitter: int,
    min_iof: float,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    for parent, values in objects.items():
        for obj in values:
            if obj.cls not in TARGETS:
                continue
            candidate = candidate_for(
                split, obj, sizes[parent], thresholds, seed, crop_size, jitter, min_iof
            )
            if candidate is not None:
                candidates.append(candidate)
    return candidates


def quota_map(total: int, strata: list[str], seed: int) -> dict[str, int]:
    base, extra = divmod(total, len(strata))
    order = strata.copy()
    random.Random(seed).shuffle(order)
    return {name: base + int(name in set(order[:extra])) for name in strata}


def choose_parent_set(
    candidates: list[Candidate], n_parents: int, strata: list[str], rng: random.Random
) -> list[str]:
    by_stratum: dict[str, list[str]] = {}
    for stratum in strata:
        parents = sorted({candidate.parent for candidate in candidates if candidate.stratum == stratum})
        rng.shuffle(parents)
        by_stratum[stratum] = parents
    chosen: list[str] = []
    seen: set[str] = set()
    positions = Counter()
    while len(chosen) < n_parents:
        progressed = False
        for stratum in strata:
            values = by_stratum[stratum]
            while positions[stratum] < len(values) and values[positions[stratum]] in seen:
                positions[stratum] += 1
            if positions[stratum] >= len(values):
                continue
            parent = values[positions[stratum]]
            positions[stratum] += 1
            seen.add(parent)
            chosen.append(parent)
            progressed = True
            if len(chosen) == n_parents:
                break
        if not progressed:
            raise RuntimeError(f"Only found {len(chosen)} distinct parents, need {n_parents}")
    return chosen


def select_crops(
    candidates: list[Candidate], total: int, n_parents: int, max_per_parent: int,
    seed: int,
) -> tuple[list[Candidate], dict[str, int]]:
    strata = [f"{cls}/{size}" for cls in TARGETS for size in SIZE_NAMES]
    quotas = quota_map(total, strata, seed)
    for attempt in range(1000):
        rng = random.Random(seed + attempt * 1009)
        parent_set = choose_parent_set(candidates, n_parents, strata, rng)
        parent_candidates: dict[str, list[Candidate]] = defaultdict(list)
        for candidate in candidates:
            if candidate.parent in set(parent_set):
                parent_candidates[candidate.parent].append(candidate)
        selected: list[Candidate] = []
        used_keys: set[tuple[str, int]] = set()
        counts = Counter()
        parent_counts = Counter()

        parent_order = parent_set.copy()
        rng.shuffle(parent_order)
        success = True
        for parent in parent_order:
            options = parent_candidates[parent].copy()
            rng.shuffle(options)
            options.sort(key=lambda c: (counts[c.stratum] / quotas[c.stratum], c.stratum))
            picked = next(
                (c for c in options if counts[c.stratum] < quotas[c.stratum]), None
            )
            if picked is None:
                success = False
                break
            selected.append(picked)
            used_keys.add((picked.parent, picked.object_index))
            counts[picked.stratum] += 1
            parent_counts[picked.parent] += 1
        if not success:
            continue

        by_stratum: dict[str, list[Candidate]] = defaultdict(list)
        for candidate in candidates:
            if candidate.parent in parent_candidates:
                by_stratum[candidate.stratum].append(candidate)
        for values in by_stratum.values():
            rng.shuffle(values)
        for stratum in strata:
            for candidate in by_stratum[stratum]:
                if counts[stratum] >= quotas[stratum]:
                    break
                key = (candidate.parent, candidate.object_index)
                if key in used_keys or parent_counts[candidate.parent] >= max_per_parent:
                    continue
                selected.append(candidate)
                used_keys.add(key)
                counts[stratum] += 1
                parent_counts[candidate.parent] += 1
        if (
            len(selected) == total
            and len(parent_counts) == n_parents
            and all(counts[name] == quotas[name] for name in strata)
            and max(parent_counts.values()) <= max_per_parent
        ):
            rng.shuffle(selected)
            return selected, quotas
    raise RuntimeError("Unable to satisfy crop, parent, stratum, and parent-cap constraints")


def clipped_obb(obj: Obj, left: int, top: int, crop_size: int, min_iof: float = 0.7):
    points = np.asarray(obj.points, dtype=np.float32).reshape(4, 2)
    rect = np.array(
        [[left, top], [left + crop_size, top], [left + crop_size, top + crop_size], [left, top + crop_size]],
        dtype=np.float32,
    )
    area = polygon_area(points)
    inter_area, inter = cv2.intersectConvexConvex(points, rect)
    if inter is None or area <= 0 or float(inter_area / area) < min_iof:
        return None
    local = inter.reshape(-1, 2) - np.array([left, top], dtype=np.float32)
    if len(local) != 4:
        local = cv2.boxPoints(cv2.minAreaRect(local.astype(np.float32)))
    local[:, 0] = np.clip(local[:, 0], 0, crop_size)
    local[:, 1] = np.clip(local[:, 1], 0, crop_size)
    return local / float(crop_size)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def materialize(
    raw: Path, out: Path, split: str, selected: list[Candidate],
    objects: dict[str, list[Obj]], crop_size: int,
) -> list[dict]:
    hr_dir = out / f"{split}_hr"
    label_dir = out / "labels" / split
    hr_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    image_cache: dict[str, Image.Image] = {}
    for position, candidate in enumerate(selected):
        if candidate.parent not in image_cache:
            image_cache[candidate.parent] = Image.open(
                image_path(raw, candidate.split, candidate.parent)
            ).convert("RGB")
        image = image_cache[candidate.parent]
        box = (
            candidate.crop_left, candidate.crop_top,
            candidate.crop_left + crop_size, candidate.crop_top + crop_size,
        )
        crop = image.crop(box)
        filename = f"{split}_{position:04d}_{candidate.parent}.png"
        crop.save(hr_dir / filename, compress_level=1)
        label_lines: list[str] = []
        retained_classes: list[str] = []
        for obj in objects[candidate.parent]:
            normalized = clipped_obb(
                obj, candidate.crop_left, candidate.crop_top, crop_size, min_iof=0.7
            )
            if normalized is None:
                continue
            coords = " ".join(f"{float(value):.8f}" for value in normalized.reshape(-1))
            label_lines.append(f"{CLASS_TO_ID[obj.cls]} {coords}")
            retained_classes.append(obj.cls)
        (label_dir / filename.replace(".png", ".txt")).write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8"
        )
        rows.append({
            "split": split,
            "position": position,
            "filename": filename,
            "class_name": candidate.target_class,
            "exclude_from_eval": False,
            "parent_id": candidate.parent,
            "source_split": candidate.split,
            "target_object_index": candidate.object_index,
            "target_class": candidate.target_class,
            "size_group": candidate.size_group,
            "stratum": candidate.stratum,
            "crop_left": candidate.crop_left,
            "crop_top": candidate.crop_top,
            "target_iof": f"{candidate.target_iof:.8f}",
            "retained_labels": len(label_lines),
            "retained_classes": ";".join(sorted(set(retained_classes))),
            "image_sha256": hashlib.sha256((hr_dir / filename).read_bytes()).hexdigest(),
        })
    for image in image_cache.values():
        image.close()
    write_csv(out / f"{split}_manifest.csv", rows)
    return rows


def choose_monitor_parents(train_rows: list[dict], n_parents: int, n_images: int, seed: int) -> set[str]:
    counts = Counter(row["parent_id"] for row in train_rows)
    parents = sorted(counts)
    random.Random(seed).shuffle(parents)
    # Dynamic program for exactly 120 parents and 346 images.
    states: list[dict[int, tuple[int, int] | None]] = [dict() for _ in range(n_parents + 1)]
    states[0][0] = None
    for index, parent in enumerate(parents):
        value = counts[parent]
        for k in range(min(n_parents - 1, index), -1, -1):
            for total in list(states[k]):
                new_total = total + value
                if new_total > n_images or new_total in states[k + 1]:
                    continue
                states[k + 1][new_total] = (index, total)
    if n_images not in states[n_parents]:
        raise RuntimeError("No exact parent-isolated 1334/346 split found")
    chosen: set[str] = set()
    k, total = n_parents, n_images
    while k:
        index, previous_total = states[k][total]  # type: ignore[misc]
        chosen.add(parents[index])
        total = previous_total
        k -= 1
    return chosen


def make_detector_view(out: Path, train_rows: list[dict], monitor_parents: set[str]) -> dict:
    detector = out / "detector"
    split_rows = {
        "train": [row for row in train_rows if row["parent_id"] not in monitor_parents],
        "monitor": [row for row in train_rows if row["parent_id"] in monitor_parents],
    }
    for name, rows in split_rows.items():
        image_dir = detector / "images" / name
        label_dir = detector / "labels" / name
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for row in rows:
            filename = row["filename"]
            source_image = (out / "train_hr" / filename).resolve()
            source_label = (out / "labels" / "train" / filename.replace(".png", ".txt")).resolve()
            (image_dir / filename).symlink_to(source_image)
            (label_dir / filename.replace(".png", ".txt")).symlink_to(source_label)
        write_csv(detector / f"{name}_manifest.csv", rows)
    yaml = [
        f"path: {detector.resolve()}",
        "train: images/train",
        "val: images/monitor",
        "names:",
    ] + [f"  {index}: {name}" for index, name in enumerate(CLASSES)]
    (detector / "dota_obb.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    return {
        name: {
            "images": len(rows),
            "parents": len({row["parent_id"] for row in rows}),
        }
        for name, rows in split_rows.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=ROOT / "data/dotav1_raw/DOTAv1")
    parser.add_argument("--out", type=Path, default=ROOT / "data/dota_pilot_256_v1")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    raw, out = args.raw.resolve(), args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing nonempty output: {out}")
    out.mkdir(parents=True, exist_ok=True)

    train_objects, train_sizes = load_split(raw, "train")
    val_objects, val_sizes = load_split(raw, "val")
    thresholds = tertile_thresholds(train_objects)
    train_candidates = build_candidates(
        "train", train_objects, train_sizes, thresholds, args.seed, 256, 24, 0.7
    )
    test_candidates = build_candidates(
        "val", val_objects, val_sizes, thresholds, args.seed, 256, 24, 0.7
    )
    train_selected, train_quotas = select_crops(train_candidates, 1680, 600, 8, args.seed)
    test_selected, test_quotas = select_crops(test_candidates, 420, 187, 6, args.seed + 1)
    train_rows = materialize(raw, out, "train", train_selected, train_objects, 256)
    test_rows = materialize(raw, out, "test", test_selected, val_objects, 256)
    monitor_parents = choose_monitor_parents(train_rows, 120, 346, 20261020)
    detector_summary = make_detector_view(out, train_rows, monitor_parents)

    summary = {
        "protocol": "DOTA Formal v1 reconstructed on current server",
        "seed": args.seed,
        "raw_root": str(raw),
        "crop_size": 256,
        "target_classes": list(TARGETS),
        "target_retention_iof_min": 0.7,
        "target_center_jitter_pixels": 24,
        "size_group_rule": "per-class target-area tertiles estimated on DOTA train",
        "size_area_thresholds": {
            cls: {"small_max": values[0], "medium_max": values[1]}
            for cls, values in thresholds.items()
        },
        "splits": {
            "train": {
                "images": len(train_rows),
                "parents": len({row["parent_id"] for row in train_rows}),
                "max_crops_per_parent": max(Counter(row["parent_id"] for row in train_rows).values()),
                "strata": dict(Counter(row["stratum"] for row in train_rows)),
                "quotas": train_quotas,
            },
            "test": {
                "images": len(test_rows),
                "parents": len({row["parent_id"] for row in test_rows}),
                "max_crops_per_parent": max(Counter(row["parent_id"] for row in test_rows).values()),
                "strata": dict(Counter(row["stratum"] for row in test_rows)),
                "quotas": test_quotas,
            },
        },
        "train_test_parent_overlap": len(
            {row["parent_id"] for row in train_rows} & {row["parent_id"] for row in test_rows}
        ),
        "detector_split_seed": 20261020,
        "detector": detector_summary,
        "reconstruction_notice": (
            "The original other-server builder was unavailable. Every reconstructed choice "
            "is recorded here; do not claim byte-identical reproduction of its split."
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
