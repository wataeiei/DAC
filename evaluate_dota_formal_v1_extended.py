#!/usr/bin/env python3
"""Complete the DOTA Formal-v1 detection audit.

The script caches detector predictions, reports fixed-threshold TP/FP/FN,
computes AP for small objects in the original 256-pixel HR coordinates, and
forms parent-level paired bootstrap intervals for the adapted-method gap.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/dota_formal_v1"
DATA = ROOT / "data/dota_pilot_256_v1"
os.environ.setdefault("YOLO_CONFIG_DIR", str(OUT / "yolo_config"))
sys.path.insert(0, str(ROOT / "third_party/dota_obb_site"))

_torchvision_ops = torch.library.Library("torchvision", "DEF")
_torchvision_ops.define("nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor")
_torchvision_ops.define("qnms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor")
import torchvision  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.metrics import batch_probiou, compute_ap  # noqa: E402
from ultralytics.utils.nms import TorchNMS  # noqa: E402
from ultralytics.utils.ops import xyxyxyxy2xywhr  # noqa: E402

torchvision.ops.nms = TorchNMS.nms

METHODS = (
    "HR", "Bicubic", "Base-DiT4SR",
    "All-LoRA-S42", "All-LoRA-S43", "All-LoRA-S44",
    "Ours-S42", "Ours-S43", "Ours-S44",
)
TARGET_IDS = (0, 1, 10)
IOU_THRESHOLDS = np.arange(0.50, 0.96, 0.05)
SMALL_AREA = 32.0**2

_BOOT_PER_METHOD = None
_BOOT_PARENTS = None
_BOOT_IMAGES_BY_PARENT = None


def polygon_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa = float(abs(cv2.contourArea(a.astype(np.float32))))
    ab = float(abs(cv2.contourArea(b.astype(np.float32))))
    if aa <= 0 or ab <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    return float(inter / max(aa + ab - float(inter), 1e-12))


def load_manifest() -> tuple[list[str], dict[str, str]]:
    with (DATA / "test_manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    names = [Path(row["filename"]).stem for row in rows]
    parents = {Path(row["filename"]).stem: row["parent_id"] for row in rows}
    if len(names) != 420 or len(set(parents.values())) != 187:
        raise RuntimeError("Formal-v1 manifest is not the frozen 420-crop/187-parent split")
    return names, parents


def load_ground_truth(names: list[str]) -> dict[str, list[dict]]:
    output: dict[str, list[dict]] = {}
    for name in names:
        objects = []
        label = DATA / "labels/test" / f"{name}.txt"
        for line in label.read_text(encoding="utf-8").splitlines():
            values = line.split()
            cls = int(values[0])
            polygon = np.asarray([float(x) for x in values[1:9]], dtype=np.float32).reshape(4, 2)
            polygon *= 256.0
            objects.append({
                "class_id": cls,
                "polygon": polygon,
                "area": float(abs(cv2.contourArea(polygon))),
            })
        output[name] = objects
    return output


def cache_predictions(method: str, names: list[str], model: YOLO, cache: Path) -> None:
    if cache.is_file():
        return
    image_dir = OUT / "detector_views" / method / "images/test"
    images = [str(image_dir / f"{name}.png") for name in names]
    results = model.predict(
        source=images, imgsz=1024, conf=0.001, iou=0.7, device=0,
        batch=4, stream=True, verbose=False,
    )
    records = {}
    for name, result in zip(names, results):
        obb = result.obb
        records[name] = [] if obb is None else [
            {
                "class_id": int(cls),
                "confidence": float(conf),
                "polygon": polygon.tolist(),
            }
            for polygon, conf, cls in zip(
                obb.xyxyxyxy.detach().cpu().numpy(),
                obb.conf.detach().cpu().numpy(),
                obb.cls.detach().cpu().numpy(),
            )
        ]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(records) + "\n", encoding="utf-8")


def image_matches(predictions: list[dict], truth: list[dict], class_ids: tuple[int, ...], small_only=False):
    scores, matched = [], []
    gt_count = 0
    for cls in class_ids:
        gt_all = [item for item in truth if item["class_id"] == cls]
        gt_eval = [item for item in gt_all if (not small_only or item["area"] < SMALL_AREA)]
        gt_ignore = [item for item in gt_all if small_only and item["area"] >= SMALL_AREA]
        gt_count += len(gt_eval)
        preds = sorted(
            [item for item in predictions if item["class_id"] == cls],
            key=lambda item: item["confidence"], reverse=True,
        )
        # Ultralytics OBB AP uses probabilistic IoU, whereas the separate
        # fixed-count audit below deliberately uses polygon IoU.
        pred_polygons = np.asarray([item["polygon"] for item in preds], dtype=np.float32)
        gt_polygons = np.asarray([item["polygon"] for item in gt_all], dtype=np.float32)
        if len(preds) and len(gt_all):
            pred_xywhr = xyxyxyxy2xywhr(pred_polygons)
            gt_xywhr = xyxyxyxy2xywhr(gt_polygons)
            iou_all = batch_probiou(gt_xywhr, pred_xywhr).cpu().numpy().T
        else:
            iou_all = np.zeros((len(preds), len(gt_all)), dtype=np.float32)
        eval_indices = [
            index for index, item in enumerate(gt_all)
            if not small_only or item["area"] < SMALL_AREA
        ]
        ignore_indices = [
            index for index, item in enumerate(gt_all)
            if small_only and item["area"] >= SMALL_AREA
        ]
        class_matches = np.full((len(preds), len(IOU_THRESHOLDS)), -1, dtype=np.int8)
        for threshold_index, threshold in enumerate(IOU_THRESHOLDS):
            true_predictions = set()
            if eval_indices and len(preds):
                matrix = iou_all[:, eval_indices].T  # labels x detections
                matches = np.argwhere(matrix >= threshold)
                if len(matches) > 1:
                    matches = matches[np.argsort(matrix[matches[:, 0], matches[:, 1]])[::-1]]
                    matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                    matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
                true_predictions = {int(index) for index in matches[:, 1]} if len(matches) else set()
            for pred_index in range(len(preds)):
                if pred_index in true_predictions:
                    class_matches[pred_index, threshold_index] = 1
                elif small_only and ignore_indices and np.any(iou_all[pred_index, ignore_indices] >= threshold):
                    class_matches[pred_index, threshold_index] = -1
                else:
                    class_matches[pred_index, threshold_index] = 0
        scores.extend(float(pred["confidence"]) for pred in preds)
        matched.extend(class_matches)
    if not scores:
        return np.empty(0), np.empty((0, len(IOU_THRESHOLDS)), dtype=np.int8), gt_count
    return np.asarray(scores), np.stack(matched), gt_count


def ap_from_rows(scores: np.ndarray, matches: np.ndarray, gt_count: int) -> tuple[float, np.ndarray]:
    if gt_count == 0:
        return float("nan"), np.full(len(IOU_THRESHOLDS), np.nan)
    order = np.argsort(-scores, kind="stable")
    matches = matches[order]
    aps = []
    for column in range(matches.shape[1]):
        values = matches[:, column]
        valid = values >= 0
        tp = np.cumsum(values[valid] == 1)
        fp = np.cumsum(values[valid] == 0)
        recall = tp / max(gt_count, 1)
        precision = tp / np.maximum(tp + fp, 1)
        aps.append(float(compute_ap(recall, precision)[0]))
    return float(np.mean(aps)), np.asarray(aps)


def assemble(per_image: dict, selected_names: list[str]):
    scores, matches, gt_count = [], [], 0
    for name in selected_names:
        score, match, count = per_image[name]
        scores.append(score)
        matches.append(match)
        gt_count += count
    return (
        np.concatenate(scores) if scores else np.empty(0),
        np.concatenate(matches) if matches else np.empty((0, len(IOU_THRESHOLDS)), dtype=np.int8),
        gt_count,
    )


def bootstrap_one(index: int) -> float:
    """One deterministic parent-level bootstrap replicate (fork workers)."""
    rng = np.random.default_rng(np.random.SeedSequence([20261104, index]))
    sampled_parents = rng.choice(_BOOT_PARENTS, len(_BOOT_PARENTS), replace=True)
    selected = [name for parent in sampled_parents for name in _BOOT_IMAGES_BY_PARENT[parent]]
    all_values, ours_values = [], []
    for seed in (42, 43, 44):
        for prefix, destination in (("All-LoRA", all_values), ("Ours", ours_values)):
            class_values = []
            for cls in TARGET_IDS:
                score, match, count = assemble(_BOOT_PER_METHOD[f"{prefix}-S{seed}"][cls], selected)
                class_values.append(ap_from_rows(score, match, count)[0])
            destination.append(float(np.nanmean(class_values)))
    return float(np.mean(ours_values) - np.mean(all_values))


def fixed_counts(predictions: dict, truth: dict, names: list[str], class_ids: tuple[int, ...]):
    tp = fp = fn = 0
    for name in names:
        for cls in class_ids:
            gt = [item for item in truth[name] if item["class_id"] == cls]
            preds = sorted(
                [item for item in predictions[name] if item["class_id"] == cls and item["confidence"] >= 0.5],
                key=lambda item: item["confidence"], reverse=True,
            )
            used = set()
            for pred in preds:
                poly = np.asarray(pred["polygon"], dtype=np.float32)
                ious = [polygon_iou(poly, item["polygon"]) for item in gt]
                best = -1
                if ious:
                    for candidate in np.argsort(-np.asarray(ious)):
                        candidate = int(candidate)
                        if ious[candidate] < 0.5:
                            break
                        if candidate not in used:
                            best = candidate
                            break
                if best >= 0:
                    tp += 1
                    used.add(best)
                else:
                    fp += 1
            fn += len(gt) - len(used)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    names, parent_of = load_manifest()
    truth = load_ground_truth(names)
    model = YOLO(str(OUT / "detector/weights/best.pt"), task="obb")
    cache_dir = OUT / "detection_extended/predictions"
    for method in METHODS:
        cache_predictions(method, names, model, cache_dir / f"{method}.json")
    del model
    torch.cuda.empty_cache()

    precomputed_path = OUT / "detection_extended/precomputed_matches_v4.pkl"
    if precomputed_path.is_file():
        with precomputed_path.open("rb") as handle:
            rows, per_method = pickle.load(handle)
        print("loaded cached per-image polygon matches", flush=True)
    else:
        per_method = {}
        rows = []
        for method in METHODS:
            predictions = json.loads((cache_dir / f"{method}.json").read_text(encoding="utf-8"))
            standard = {
                cls: {name: image_matches(predictions[name], truth[name], (cls,)) for name in names}
                for cls in TARGET_IDS
            }
            small = {
                cls: {name: image_matches(predictions[name], truth[name], (cls,), True) for name in names}
                for cls in TARGET_IDS
            }
            target_values, target50_values, small_values, small50_values = [], [], [], []
            count = count_small = 0
            for cls in TARGET_IDS:
                score, match, cls_count = assemble(standard[cls], names)
                class_ap, class_curve = ap_from_rows(score, match, cls_count)
                target_values.append(class_ap); target50_values.append(float(class_curve[0])); count += cls_count
                score, match, cls_small_count = assemble(small[cls], names)
                class_small_ap, class_small_curve = ap_from_rows(score, match, cls_small_count)
                small_values.append(class_small_ap); small50_values.append(float(class_small_curve[0])); count_small += cls_small_count
            target_ap, target50 = float(np.nanmean(target_values)), float(np.nanmean(target50_values))
            small_ap, small50 = float(np.nanmean(small_values)), float(np.nanmean(small50_values))
            counts = fixed_counts(predictions, truth, names, TARGET_IDS)
            row = {
                "method": method,
                "target_map50_95_recomputed": target_ap,
                "target_map50_recomputed": target50,
                "target_ap_small50_95": small_ap,
                "target_ap_small50": small50,
                "num_target_gt": count,
                "num_small_target_gt": count_small,
                **counts,
            }
            rows.append(row)
            per_method[method] = standard
        precomputed_path.parent.mkdir(parents=True, exist_ok=True)
        with precomputed_path.open("wb") as handle:
            pickle.dump((rows, per_method), handle, protocol=pickle.HIGHEST_PROTOCOL)
        print("cached per-image polygon matches", flush=True)

    parents = sorted(set(parent_of.values()))
    images_by_parent = defaultdict(list)
    for name in names:
        images_by_parent[parent_of[name]].append(name)
    global _BOOT_PER_METHOD, _BOOT_PARENTS, _BOOT_IMAGES_BY_PARENT
    _BOOT_PER_METHOD = per_method
    _BOOT_PARENTS = parents
    _BOOT_IMAGES_BY_PARENT = dict(images_by_parent)
    bootstrap_rows = []
    context = mp.get_context("fork")
    with context.Pool(processes=min(6, os.cpu_count() or 1)) as pool:
        for completed, value in enumerate(pool.imap(bootstrap_one, range(args.bootstrap), chunksize=10), 1):
            bootstrap_rows.append(value)
            if completed % 1000 == 0:
                print(f"bootstrap {completed}/{args.bootstrap}", flush=True)
    values = np.asarray(bootstrap_rows)
    bootstrap = {
        "metric": "Ours minus All-LoRA target mAP50-95",
        "unit": "absolute AP",
        "resampling_unit": "DOTA validation parent image",
        "num_parents": len(parents),
        "num_resamples": args.bootstrap,
        "seed": 20261104,
        "mean_difference": float(np.mean(values)),
        "ci95_percentile": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
    }
    destination = OUT / "detection_extended"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "extended_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (destination / "parent_bootstrap.json").write_text(json.dumps(bootstrap, indent=2) + "\n")
    print(json.dumps({"metrics": rows, "bootstrap": bootstrap}, indent=2), flush=True)


if __name__ == "__main__":
    main()
