#!/usr/bin/env python3
"""Train the random-initialized DOTA Formal v1 YOLO11n-OBB detector."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/dota_formal_v1"
DETECTOR = OUT / "detector"
os.environ.setdefault("YOLO_CONFIG_DIR", str(OUT / "yolo_config"))
sys.path.insert(0, str(ROOT / "third_party/dota_obb_site"))

# This platform's torchvision wheel lacks schemas imported by Ultralytics.
# Rotated validation uses Ultralytics' PyTorch implementation, but imports
# still require the operator names to exist.
_torchvision_ops = torch.library.Library("torchvision", "DEF")
_torchvision_ops.define("nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor")
_torchvision_ops.define("qnms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor")

from ultralytics import YOLO  # noqa: E402


def main() -> None:
    data = (ROOT / "data/dota_pilot_256_v1/detector/dota_obb.yaml").resolve()
    model_yaml = (
        ROOT / "third_party/dota_obb_site/ultralytics/cfg/models/11/yolo11-obb.yaml"
    ).resolve()
    if not data.exists():
        raise SystemExit(f"Missing Formal-v1 data: {data}")
    DETECTOR.parent.mkdir(parents=True, exist_ok=True)
    run = {
        "protocol": "DOTA Formal v1",
        "model": "YOLO11n-OBB",
        "initialization": "random model YAML; no pretrained checkpoint",
        "data": str(data),
        "training_images": 1334,
        "training_parents": 480,
        "monitoring_images": 346,
        "monitoring_parents": 120,
        "epochs": 100,
        "batch_size": 4,
        "input_size": 1024,
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "weight_decay": 0.0005,
        "amp": False,
        "nms_iou": 0.7,
        "training_seed": 2026,
        "checkpoint_selection": "best monitoring mAP50-95",
    }
    (OUT / "detector_training_protocol.json").write_text(
        json.dumps(run, indent=2) + "\n", encoding="utf-8"
    )
    model = YOLO(str(model_yaml), task="obb")
    model.train(
        data=str(data),
        epochs=100,
        patience=100,
        imgsz=1024,
        batch=4,
        device=0,
        workers=2,
        project=str(OUT),
        name="detector",
        exist_ok=True,
        pretrained=False,
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        seed=2026,
        deterministic=True,
        amp=False,
        iou=0.7,
        cache=False,
        save=True,
        plots=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
