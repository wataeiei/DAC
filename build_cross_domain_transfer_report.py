#!/usr/bin/env python3
"""Build a consolidated AID/UCM cross-domain transfer report."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


EXPERIMENTS = [
    {
        "model": "DiT4SR",
        "train": "UCM",
        "test": "AID",
        "base": "Base-DiT4SR",
        "lora": "UCM-All-LoRA-1000",
        "iqa_base": "Base-DiT4SR",
        "iqa_lora": "UCM-All-LoRA-1000",
        "sr": "outputs/dit4sr_q_ucm_all_lora_1000_aid_test420/sr_metrics_summary.csv",
        "semantic": "outputs/dit4sr_q_ucm_all_lora_1000_aid_test420_semantic/semantic_metrics_summary.csv",
        "iqa": "outputs/dit4sr_q_ucm_all_lora_1000_aid_test420_iqa/iqa_metrics_summary.csv",
        "paired": "outputs/paired_dit4sr_ucm_train_aid_test420_base_vs_lora/paired_continuous_tests.csv",
        "mcnemar": "outputs/paired_dit4sr_ucm_train_aid_test420_base_vs_lora/mcnemar_test.csv",
    },
    {
        "model": "TSD-SR",
        "train": "UCM",
        "test": "AID",
        "base": "Base-TSD-SR",
        "lora": "UCM-All-LoRA-1000",
        "iqa_base": "Base-TSD-SR",
        "iqa_lora": "UCM-All-LoRA-1000",
        "sr": "outputs/tsdsr_ucm_all_lora_1000_aid_test420/sr_metrics_summary.csv",
        "semantic": "outputs/tsdsr_ucm_all_lora_1000_aid_test420_semantic/semantic_metrics_summary.csv",
        "iqa": "outputs/tsdsr_ucm_all_lora_1000_aid_test420_iqa/iqa_metrics_summary.csv",
        "paired": "outputs/paired_tsdsr_ucm_train_aid_test420_base_vs_lora/paired_continuous_tests.csv",
        "mcnemar": "outputs/paired_tsdsr_ucm_train_aid_test420_base_vs_lora/mcnemar_test.csv",
    },
    {
        "model": "DiT4SR",
        "train": "AID",
        "test": "UCM",
        "base": "Base-DiT4SR",
        "lora": "AID-All-LoRA-1000",
        "iqa_base": "DiT4SR-Base",
        "iqa_lora": "DiT4SR-AID-All-LoRA-1000",
        "sr": "outputs/dit4sr_q_aid_all_lora_1000_ucm_test419/sr_metrics_summary.csv",
        "semantic": "outputs/dit4sr_q_aid_all_lora_1000_ucm_test419_semantic/semantic_metrics_summary.csv",
        "iqa": "outputs/aid_train_ucm_test419_iqa_dit4sr_tsdsr/iqa_metrics_summary.csv",
        "paired": "outputs/paired_dit4sr_aid_train_ucm_test419_base_vs_lora/paired_continuous_tests.csv",
        "mcnemar": "outputs/paired_dit4sr_aid_train_ucm_test419_base_vs_lora/mcnemar_test.csv",
    },
    {
        "model": "TSD-SR",
        "train": "AID",
        "test": "UCM",
        "base": "Base-TSD-SR",
        "lora": "AID-All-LoRA-1000",
        "iqa_base": "TSD-SR-Base",
        "iqa_lora": "TSD-SR-AID-All-LoRA-1000",
        "sr": "outputs/tsdsr_aid_all_lora_1000_ucm_test419/sr_metrics_summary.csv",
        "semantic": "outputs/tsdsr_aid_all_lora_1000_ucm_test419_semantic/semantic_metrics_summary.csv",
        "iqa": "outputs/aid_train_ucm_test419_iqa_dit4sr_tsdsr/iqa_metrics_summary.csv",
        "paired": "outputs/paired_tsdsr_aid_train_ucm_test419_base_vs_lora/paired_continuous_tests.csv",
        "mcnemar": "outputs/paired_tsdsr_aid_train_ucm_test419_base_vs_lora/mcnemar_test.csv",
    },
]


def holm_adjust(values: list[float]) -> list[float]:
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(values) - rank) * float(values[index]))
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def select(frame: pd.DataFrame, method: str) -> pd.Series:
    rows = frame[frame["method"] == method]
    if len(rows) != 1:
        raise SystemExit(f"Expected one row for {method!r}, found {len(rows)}")
    return rows.iloc[0]


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def fmt_p(value: float) -> str:
    return f"{value:.2e}" if value < 0.001 else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_dir", default="outputs/cross_domain_aid_ucm_summary"
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for spec in EXPERIMENTS:
        sr = pd.read_csv(spec["sr"])
        semantic = pd.read_csv(spec["semantic"])
        iqa = pd.read_csv(spec["iqa"])
        paired = pd.read_csv(spec["paired"]).set_index("metric")
        mcnemar = pd.read_csv(spec["mcnemar"]).iloc[0]
        sr_base, sr_lora = select(sr, spec["base"]), select(sr, spec["lora"])
        sem_base = select(semantic, spec["base"])
        sem_lora = select(semantic, spec["lora"])
        iqa_base = select(iqa, spec["iqa_base"])
        iqa_lora = select(iqa, spec["iqa_lora"])

        row = {
            "model": spec["model"],
            "train_dataset": spec["train"],
            "test_dataset": spec["test"],
            "num_images": int(sr_lora["num_images"]),
            "base_method": spec["base"],
            "lora_method": spec["lora"],
            "mean_inference_time_base_s": sr_base["mean_inference_time_s"],
            "mean_inference_time_lora_s": sr_lora["mean_inference_time_s"],
        }
        sources = {
            "psnr": (sr_base["mean_psnr"], sr_lora["mean_psnr"]),
            "ssim": (sr_base["mean_ssim"], sr_lora["mean_ssim"]),
            "lpips": (iqa_base["mean_lpips"], iqa_lora["mean_lpips"]),
            "musiq": (iqa_base["mean_musiq"], iqa_lora["mean_musiq"]),
            "maniqa": (iqa_base["mean_maniqa"], iqa_lora["mean_maniqa"]),
            "clipiqa": (iqa_base["mean_clipiqa"], iqa_lora["mean_clipiqa"]),
            "liqe": (iqa_base["mean_liqe"], iqa_lora["mean_liqe"]),
        }
        for metric, (base, lora) in sources.items():
            test = paired.loc[metric]
            row[f"{metric}_base"] = base
            row[f"{metric}_lora"] = lora
            row[f"{metric}_delta"] = lora - base
            row[f"{metric}_delta_ci95_low"] = test["mean_difference_ci95_low"]
            row[f"{metric}_delta_ci95_high"] = test["mean_difference_ci95_high"]
            row[f"{metric}_holm_p"] = test["holm_adjusted_p"]
            row[f"{metric}_significant_0_05"] = bool(test["significant_0_05"])

        row["semantic_accuracy_base"] = sem_base["top1_accuracy"]
        row["semantic_accuracy_lora"] = sem_lora["top1_accuracy"]
        row["semantic_accuracy_delta"] = (
            sem_lora["top1_accuracy"] - sem_base["top1_accuracy"]
        )
        row["semantic_delta_ci95_low"] = mcnemar["accuracy_difference_ci95_low"]
        row["semantic_delta_ci95_high"] = mcnemar["accuracy_difference_ci95_high"]
        row["semantic_mcnemar_p"] = mcnemar["exact_mcnemar_p"]
        rows.append(row)

    semantic_adjusted = holm_adjust([row["semantic_mcnemar_p"] for row in rows])
    for row, adjusted in zip(rows, semantic_adjusted):
        row["semantic_holm_p"] = adjusted
        row["semantic_significant_0_05"] = adjusted < 0.05

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "cross_domain_transfer_summary.csv", index=False)

    lines = [
        "# AID/UCM cross-domain transfer report",
        "",
        "Paired continuous metrics use two-sided Wilcoxon signed-rank tests with "
        "Holm correction across seven metrics within each experiment. Mean-difference "
        "95% CIs use 10,000 paired bootstrap samples. Semantic accuracy uses exact "
        "McNemar tests with Holm correction across the four transfer experiments.",
        "",
        "## Core results",
        "",
        "| Model | Train→Test | N | ΔPSNR [95% CI] | ΔSSIM [95% CI] | ΔLPIPS [95% CI] | Δ semantic accuracy [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['train_dataset']}→{row['test_dataset']} | "
            f"{row['num_images']} | {fmt(row['psnr_delta'])} "
            f"[{fmt(row['psnr_delta_ci95_low'])}, {fmt(row['psnr_delta_ci95_high'])}], "
            f"p={fmt_p(row['psnr_holm_p'])} | {fmt(row['ssim_delta'])} "
            f"[{fmt(row['ssim_delta_ci95_low'])}, {fmt(row['ssim_delta_ci95_high'])}], "
            f"p={fmt_p(row['ssim_holm_p'])} | {fmt(row['lpips_delta'])} "
            f"[{fmt(row['lpips_delta_ci95_low'])}, {fmt(row['lpips_delta_ci95_high'])}], "
            f"p={fmt_p(row['lpips_holm_p'])} | "
            f"{100 * row['semantic_accuracy_delta']:.2f} pp "
            f"[{100 * row['semantic_delta_ci95_low']:.2f}, "
            f"{100 * row['semantic_delta_ci95_high']:.2f}], "
            f"p={fmt_p(row['semantic_holm_p'])} |"
        )

    lines.extend([
        "",
        "## No-reference IQA deltas",
        "",
        "Positive deltas are favorable for all metrics in this table.",
        "",
        "| Model | Train→Test | ΔMUSIQ | ΔMANIQA | ΔCLIPIQA | ΔLIQE |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in rows:
        cells = []
        for metric in ("musiq", "maniqa", "clipiqa", "liqe"):
            marker = "*" if row[f"{metric}_significant_0_05"] else ""
            cells.append(f"{fmt(row[f'{metric}_delta'])}{marker}")
        lines.append(
            f"| {row['model']} | {row['train_dataset']}→{row['test_dataset']} | "
            + " | ".join(cells)
            + " |"
        )

    lines.extend([
        "",
        "`*` Holm-adjusted p < 0.05.",
        "",
        "## Conclusions",
        "",
        "- DiT4SR improves PSNR, SSIM, LPIPS, and semantic accuracy significantly in both transfer directions.",
        "- TSD-SR improves PSNR and LPIPS significantly in both directions. Its AID→UCM SSIM change is not significant.",
        "- TSD-SR semantic changes are not significant in either direction after correction.",
        "- TSD-SR LoRA significantly reduces every no-reference IQA score in both directions, despite improving reference-based reconstruction metrics.",
        "",
        "## Qualitative TSD-SR conflict audit",
        "",
        "The automatically ranked conflict cases show that domain LoRA generally "
        "moves large-scale structure closer to HR, which explains the PSNR/LPIPS "
        "gains, while introducing visible grid-like or speckled texture and "
        "over-sharpening artifacts. These artifacts provide a plausible visual "
        "explanation for the consistent decline in no-reference IQA.",
        "",
        "- [UCM→AID ranked cases](../tsdsr_cross_domain_iqa_conflicts/ucm_train_aid_test_ranked.csv)",
        "- [UCM→AID contact sheet](../tsdsr_cross_domain_iqa_conflicts/ucm_train_aid_test_top_conflicts.png)",
        "- [AID→UCM ranked cases](../tsdsr_cross_domain_iqa_conflicts/aid_train_ucm_test_ranked.csv)",
        "- [AID→UCM contact sheet](../tsdsr_cross_domain_iqa_conflicts/aid_train_ucm_test_top_conflicts.png)",
    ])
    (output_dir / "cross_domain_transfer_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Wrote report to {output_dir}")


if __name__ == "__main__":
    main()
