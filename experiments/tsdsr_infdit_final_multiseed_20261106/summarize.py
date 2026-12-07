#!/usr/bin/env python3
"""Collect final-v1.3 TSD-SR/AID and Inf-DiT/UCM multiseed results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(".")
OUT = ROOT / "outputs/tsdsr_infdit_final_multiseed_20261106"
DEST = ROOT / "paper_results/tsdsr_infdit_final_multiseed_20261106"
DEST.mkdir(parents=True, exist_ok=True)


def one_row(frame: pd.DataFrame, label: str) -> dict:
    row = frame.loc[frame["method"] == label]
    if len(row) != 1:
        raise RuntimeError(f"Expected one row for {label!r}, found {len(row)}")
    return row.iloc[0].to_dict()


def tsdsr_rows() -> list[dict]:
    eval_dir = OUT / "tsdsr_aid/evaluation"
    sr = pd.read_csv(eval_dir / "sr_metrics_summary.csv")
    iqa = pd.read_csv(eval_dir / "iqa/iqa_metrics_summary.csv")
    sem = pd.read_csv(eval_dir / "semantic/semantic_metrics_summary.csv")
    rows = []
    for method_dir, label in (("all", "All-LoRA"), ("ours", "Ours")):
        for seed in (42, 43, 44):
            source = f"{label}-S{seed}"
            summary = pd.read_csv(OUT / f"tsdsr_aid/{method_dir}_seed{seed}/summary.csv").iloc[0]
            a, b, c = one_row(sr, source), one_row(iqa, source), one_row(sem, source)
            rows.append({
                "backbone": "TSD-SR", "dataset": "AID", "method": label, "seed": seed,
                "psnr": a.get("mean_psnr"), "ssim": a.get("mean_ssim"),
                "lpips": b.get("mean_lpips"), "musiq": b.get("mean_musiq"),
                "maniqa": b.get("mean_maniqa"), "clipiqa": b.get("mean_clipiqa"),
                "liqe": b.get("mean_liqe"), "top1": c.get("top1_accuracy"),
                "macro_f1": c.get("macro_f1"), "balanced_accuracy": c.get("balanced_accuracy"),
                "train_time_s": summary.get("train_step_time_s"),
                "steady_train_time_s": summary.get("steady_train_step_time_s", 0) * summary.get("steady_timed_steps", 0),
                "peak_cuda_mem_mb": summary.get("peak_cuda_mem_mb"),
                "adapter_size_mb": summary.get("adapter_size_mb"),
                "mean_bypassed_blocks": summary.get("mean_skipped_blocks"),
            })
    return rows


def infdit_rows() -> list[dict]:
    eval_dir = OUT / "infdit_ucm/evaluation"
    iqa = pd.read_csv(eval_dir / "iqa/iqa_metrics_summary.csv")
    sem = pd.read_csv(eval_dir / "semantic/semantic_metrics_summary.csv")
    rows = []
    for method_dir, label in (("all", "All-LoRA"), ("ours", "Ours")):
        for seed in (42, 43, 44):
            source = f"{label}-S{seed}"
            summary_path = OUT / f"infdit_ucm/seed{seed}/{method_dir}/summary.json"
            summary = json.loads(summary_path.read_text())
            train_log = pd.read_csv(summary_path.parent / "train_log.csv")
            skipped = train_log["skipped_blocks"].fillna("").astype(str).map(
                lambda value: len(value.split()) if value.strip() else 0
            )
            b, c = one_row(iqa, source), one_row(sem, source)
            rows.append({
                "backbone": "Inf-DiT", "dataset": "UCM", "method": label, "seed": seed,
                "psnr": b.get("mean_psnr"), "ssim": b.get("mean_ssim"),
                "lpips": b.get("mean_lpips"), "musiq": b.get("mean_musiq"),
                "maniqa": b.get("mean_maniqa"), "clipiqa": b.get("mean_clipiqa"),
                "liqe": b.get("mean_liqe"), "top1": c.get("top1_accuracy"),
                "macro_f1": c.get("macro_f1"), "balanced_accuracy": c.get("balanced_accuracy"),
                "train_time_s": summary.get("train_seconds"),
                "steady_train_time_s": summary.get("train_seconds"),
                "peak_cuda_mem_mb": 1024 * summary.get("peak_memory_gib", float("nan")),
                "adapter_size_mb": summary.get("adapter_bytes", float("nan")) / (1024 ** 2),
                "mean_bypassed_blocks": float(skipped.mean()),
            })
    return rows


def main() -> None:
    per_seed = pd.DataFrame(tsdsr_rows() + infdit_rows())
    per_seed.to_csv(DEST / "per_seed_results.csv", index=False)
    metrics = [c for c in per_seed.columns if c not in {"backbone", "dataset", "method", "seed"}]
    grouped = per_seed.groupby(["backbone", "dataset", "method"], sort=False)[metrics]
    means = grouped.mean().add_suffix("_mean")
    stds = grouped.std(ddof=1).add_suffix("_std")
    merged = means.join(stds).reset_index()
    merged.to_csv(DEST / "mean_std_results.csv", index=False)
    print(per_seed.to_string(index=False))
    print(f"\nWrote {DEST / 'per_seed_results.csv'}")
    print(f"Wrote {DEST / 'mean_std_results.csv'}")


if __name__ == "__main__":
    main()
