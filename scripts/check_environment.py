#!/usr/bin/env python3
"""Check software, GPU, policy assets, and dataset paths before a run."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import platform
import sys
from pathlib import Path

from repro_common import ROOT, dataset_config, image_count, load_config, path_value


CORE_MODULES = (
    "torch", "diffusers", "transformers", "accelerate",
    "huggingface_hub", "numpy", "PIL", "yaml",
)


def status(label: str, ok: bool, detail: str) -> dict[str, object]:
    mark = "OK" if ok else "FAIL"
    print(f"[{mark:4}] {label}: {detail}")
    return {"label": label, "ok": ok, "detail": detail}


def check_csv(path: Path, columns: set[str]) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"missing: {path}"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        rows = sum(1 for _ in reader)
    missing = columns - fields
    if missing:
        return False, f"missing columns {sorted(missing)} in {path}"
    return rows > 0, f"{rows} rows, {path}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paths.yaml")
    parser.add_argument("--datasets", nargs="+", default=["ucm"])
    parser.add_argument("--mode", choices=["quick", "formal"], default="quick")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    _, config = load_config(args.config)
    results: list[dict[str, object]] = []
    results.append(status("Python", sys.version_info >= (3, 10), platform.python_version()))
    for module_name in CORE_MODULES:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "available")
            results.append(status(f"module {module_name}", True, str(version)))
        except Exception as exc:
            results.append(status(f"module {module_name}", False, str(exc)))

    try:
        torchvision = importlib.import_module("torchvision")
        print(f"[OK  ] optional module torchvision: {torchvision.__version__}")
    except Exception as exc:
        print(
            "[WARN] optional module torchvision: direct import failed "
            f"({exc}); the released scene classifier is torchvision-free"
        )

    try:
        import torch
        cuda = torch.cuda.is_available()
        detail = torch.cuda.get_device_name(0) if cuda else "CUDA is unavailable"
        results.append(status("CUDA", cuda, detail))
        bf16 = bool(cuda and torch.cuda.is_bf16_supported())
        results.append(status("BF16", bf16, "supported" if bf16 else "unsupported"))
    except Exception as exc:
        results.append(status("CUDA", False, str(exc)))

    policy = config.get("policy", {})
    selection = path_value(policy, "selection_file")
    costs = path_value(policy, "cost_file")
    try:
        selected = json.loads(selection.read_text(encoding="utf-8")).get("selected_blocks", [])
        results.append(status("frozen placement", len(selected) == 8, f"{len(selected)} blocks, {selection}"))
    except Exception as exc:
        results.append(status("frozen placement", False, str(exc)))
    ok, detail = check_csv(costs, {"block", "reported_gflops_saved"})
    results.append(status("block cost profile", ok, detail))

    expected_train = 1 if args.mode == "quick" else 1680
    for name in args.datasets:
        entry = dataset_config(config, name)
        train = path_value(entry, "train_dir")
        evaluation = path_value(entry, "eval_dir")
        train_n, eval_n = image_count(train), image_count(evaluation)
        results.append(status(f"{name} training images", train_n >= expected_train, f"{train_n} in {train}"))
        results.append(status(f"{name} evaluation images", eval_n >= 1, f"{eval_n} in {evaluation}"))
        importance = path_value(entry, "importance_csv")
        ok, detail = check_csv(importance, {"train_step", "noise_ratio", "block", "normalized_grad_score"})
        results.append(status(f"{name} importance", ok, detail))
        if args.mode == "formal":
            expected_eval = int(entry.get("num_eval", 0))
            results.append(status(
                f"{name} formal evaluation count", eval_n == expected_eval,
                f"expected {expected_eval}, found {eval_n}",
            ))
            manifest = path_value(entry, "eval_manifest")
            results.append(status(
                f"{name} evaluation manifest", manifest.is_file(), str(manifest),
            ))
            classifier = path_value(entry, "classifier_checkpoint")
            results.append(status(
                f"{name} semantic classifier", classifier.is_file(), str(classifier),
            ))

    payload = {
        "repository": str(ROOT), "mode": args.mode, "datasets": args.datasets,
        "ok": all(bool(item["ok"]) for item in results), "checks": results,
    }
    if args.json:
        output = args.json.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not payload["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
