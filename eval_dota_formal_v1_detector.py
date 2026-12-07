#!/usr/bin/env python3
"""Evaluate the frozen Formal-v1 detector on every matched SR method."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/dota_formal_v1"
os.environ.setdefault("YOLO_CONFIG_DIR", str(OUT / "yolo_config"))
sys.path.insert(0, str(ROOT / "third_party/dota_obb_site"))

_torchvision_ops = torch.library.Library("torchvision", "DEF")
_torchvision_ops.define("nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor")
_torchvision_ops.define("qnms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor")

import torchvision  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.nms import TorchNMS  # noqa: E402

torchvision.ops.nms = TorchNMS.nms

METHODS = (
    "HR", "Bicubic", "Base-DiT4SR",
    "All-LoRA-S42", "All-LoRA-S43", "All-LoRA-S44",
    "Ours-S42", "Ours-S43", "Ours-S44",
)


def main() -> None:
    weights = OUT / "detector/weights/best.pt"
    if not weights.is_file():
        raise SystemExit(f"Missing frozen Formal-v1 detector: {weights}")
    model = YOLO(str(weights), task="obb")
    all_results = []
    for method in METHODS:
        data = OUT / "detector_views" / method / "dota_obb_test.yaml"
        metrics = model.val(
            data=str(data), imgsz=1024, batch=4, device=0, workers=2,
            project=str(OUT / "detection"), name=method, exist_ok=True,
            conf=0.001, iou=0.7, plots=False, verbose=True,
        )
        maps = [float(value) for value in metrics.box.maps]
        names = {int(key): value for key, value in model.names.items()}
        by_name = {names[index]: maps[index] for index in range(len(maps))}
        target = sum(by_name[name] for name in ("plane", "ship", "small-vehicle")) / 3
        result = {
            "method": method,
            "overall_map50_95": float(metrics.box.map),
            "overall_map50": float(metrics.box.map50),
            "overall_map75": float(metrics.box.map75),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "target_map50_95": target,
            "plane_ap50_95": by_name["plane"],
            "ship_ap50_95": by_name["ship"],
            "small_vehicle_ap50_95": by_name["small-vehicle"],
            "per_class_ap50_95": by_name,
        }
        method_out = OUT / "detection" / method / "formal_metrics.json"
        method_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        all_results.append(result)
        print(json.dumps(result, indent=2), flush=True)
    (OUT / "detection/formal_metrics_all.json").write_text(
        json.dumps(all_results, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
