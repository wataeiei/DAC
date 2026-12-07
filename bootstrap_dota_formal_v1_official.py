#!/usr/bin/env python3
"""Exact parent bootstrap from Ultralytics OBB per-image validation stats."""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/dota_formal_v1"
os.environ.setdefault("YOLO_CONFIG_DIR", str(OUT / "yolo_config"))
sys.path.insert(0, str(ROOT / "third_party/dota_obb_site"))

_ops = torch.library.Library("torchvision", "DEF")
_ops.define("nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor")
_ops.define("qnms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor")
import torchvision  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.metrics import compute_ap  # noqa: E402
from ultralytics.utils.nms import TorchNMS  # noqa: E402

torchvision.ops.nms = TorchNMS.nms

METHODS = (
    "All-LoRA-S42", "All-LoRA-S43", "All-LoRA-S44",
    "Ours-S42", "Ours-S43", "Ours-S44",
)
TARGET_IDS = (0, 1, 10)
_STATS = None
_PARENTS = None
_IMAGES_BY_PARENT = None


def target_map(per_image: dict, selected: list[str]) -> float:
    tp = np.concatenate([per_image[name]["tp"] for name in selected], axis=0)
    conf = np.concatenate([per_image[name]["conf"] for name in selected], axis=0)
    pred_cls = np.concatenate([per_image[name]["pred_cls"] for name in selected], axis=0)
    target_cls = np.concatenate([per_image[name]["target_cls"] for name in selected], axis=0)
    order = np.argsort(-conf, kind="stable")
    tp, pred_cls = tp[order], pred_cls[order]
    class_aps = []
    for cls in TARGET_IDS:
        selected_pred = pred_cls == cls
        count = int(np.sum(target_cls == cls))
        values = tp[selected_pred]
        if count == 0:
            continue
        fp = (1 - values).cumsum(0)
        true = values.cumsum(0)
        aps = []
        for column in range(values.shape[1]):
            recall = true[:, column] / count
            precision = true[:, column] / np.maximum(true[:, column] + fp[:, column], 1)
            aps.append(float(compute_ap(recall, precision)[0]))
        class_aps.append(float(np.mean(aps)))
    return float(np.mean(class_aps))


def one_bootstrap(index: int) -> float:
    rng = np.random.default_rng(np.random.SeedSequence([20261104, index]))
    sampled = rng.choice(_PARENTS, len(_PARENTS), replace=True)
    names = [name for parent in sampled for name in _IMAGES_BY_PARENT[parent]]
    all_ap = np.mean([target_map(_STATS[f"All-LoRA-S{seed}"], names) for seed in (42, 43, 44)])
    ours_ap = np.mean([target_map(_STATS[f"Ours-S{seed}"], names) for seed in (42, 43, 44)])
    return float(ours_ap - all_ap)


def collect_official_stats() -> dict:
    cache = OUT / "detection_extended/official_per_image_stats.pkl"
    if cache.is_file():
        with cache.open("rb") as handle:
            return pickle.load(handle)
    model = YOLO(str(OUT / "detector/weights/best.pt"), task="obb")
    state = {"stats": None, "count": 0, "completed": []}

    def on_start(_validator):
        state["stats"] = {key: [] for key in ("tp", "conf", "pred_cls", "target_cls")}
        state["count"] = 0

    def on_batch_end(validator):
        current = validator.metrics.stats
        end = len(current["tp"])
        for key in state["stats"]:
            state["stats"][key].extend(np.asarray(value).copy() for value in current[key][state["count"]:end])
        state["count"] = end

    def on_end(validator):
        files = [Path(path).stem for path in validator.dataloader.dataset.im_files]
        state["completed"].append((state["stats"], files))

    model.add_callback("on_val_start", on_start)
    model.add_callback("on_val_batch_end", on_batch_end)
    model.add_callback("on_val_end", on_end)
    output = {}
    for method in METHODS:
        data = OUT / "detector_views" / method / "dota_obb_test.yaml"
        model.val(
            data=str(data), imgsz=1024, batch=4, device=0, workers=2,
            project=str(OUT / "detection_extended/official_val"), name=method,
            exist_ok=True, conf=0.001, iou=0.7, plots=False, verbose=False,
        )
        stats, files = state["completed"][-1]
        lengths = {key: len(values) for key, values in stats.items()}
        if len(files) != 420 or any(length != 420 for length in lengths.values()):
            raise RuntimeError(
                f"Unexpected official stats shape for {method}: files={len(files)}, stats={lengths}"
            )
        per_image = {}
        for index, name in enumerate(files):
            per_image[name] = {
                key: np.asarray(stats[key][index]).copy()
                for key in ("tp", "conf", "pred_cls", "target_cls")
            }
        output[method] = per_image
        full = target_map(per_image, files)
        print(f"{method}: official-stat target mAP50-95={full:.9f}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as handle:
        pickle.dump(output, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return output


def main() -> None:
    global _STATS, _PARENTS, _IMAGES_BY_PARENT
    stats = collect_official_stats()
    with (ROOT / "data/dota_pilot_256_v1/test_manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    parent_of = {Path(row["filename"]).stem: row["parent_id"] for row in rows}
    images_by_parent = defaultdict(list)
    for name, parent in parent_of.items():
        images_by_parent[parent].append(name)
    parents = sorted(images_by_parent)
    _STATS, _PARENTS, _IMAGES_BY_PARENT = stats, parents, dict(images_by_parent)
    values = []
    with mp.get_context("fork").Pool(processes=min(6, os.cpu_count() or 1)) as pool:
        for completed, value in enumerate(pool.imap(one_bootstrap, range(10000), chunksize=10), 1):
            values.append(value)
            if completed % 1000 == 0:
                print(f"official bootstrap {completed}/10000", flush=True)
    values = np.asarray(values)
    full_names = list(parent_of)
    full_all = np.mean([target_map(stats[f"All-LoRA-S{seed}"], full_names) for seed in (42, 43, 44)])
    full_ours = np.mean([target_map(stats[f"Ours-S{seed}"], full_names) for seed in (42, 43, 44)])
    result = {
        "metric": "Ours minus All-LoRA Target mAP50-95",
        "iou": "Ultralytics OBB probabilistic IoU",
        "resampling_unit": "DOTA validation parent image",
        "num_parents": 187, "num_resamples": 10000, "seed": 20261104,
        "all_lora_full_mean": float(full_all), "ours_full_mean": float(full_ours),
        "observed_difference": float(full_ours - full_all),
        "bootstrap_mean_difference": float(np.mean(values)),
        "ci95_percentile": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
    }
    destination = OUT / "detection_extended/official_parent_bootstrap.json"
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
