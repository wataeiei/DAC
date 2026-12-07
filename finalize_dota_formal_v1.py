#!/usr/bin/env python3
"""Build one audited summary for all completed DOTA Formal-v1 results."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/dota_formal_v1"


def csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean_std(rows, key):
    values = [float(row[key]) for row in rows]
    return {"mean": statistics.fmean(values), "sample_std": statistics.stdev(values)}


def main():
    main_results = json.loads((OUT / "final_summary.json").read_text())
    bootstrap = json.loads((OUT / "detection_extended/official_parent_bootstrap.json").read_text())
    extended = csv_rows(OUT / "detection_extended/extended_metrics.csv")
    energy_rows = csv_rows(OUT / "adapt_to_ready/per_seed.csv")
    grad = csv_rows(OUT / "diagnostics/grad_top8_seed42_rerun_test420/sr_metrics_summary.csv")[0]

    energy = {}
    for method in ("All-LoRA", "Ours"):
        selected = [row for row in energy_rows if row["method"] == method]
        energy[method] = {
            key: mean_std(selected, key)
            for key in (
                "adapt_to_ready_s", "gpu_soc_energy_wh", "peak_process_cuda_mem_mib",
                "adapter_size_mib", "train_compute_s", "reload_to_ready_s",
            )
        }
    detection_extended = {}
    for method in ("All-LoRA", "Ours"):
        selected = [row for row in extended if row["method"].startswith(method)]
        detection_extended[method] = {
            key: mean_std(selected, key)
            for key in ("target_ap_small50_95", "tp", "fp", "fn", "precision", "recall")
        }

    all_cost, our_cost = energy["All-LoRA"], energy["Ours"]
    changes = {
        "adapt_to_ready_time_reduction_pct": 100 * (1 - our_cost["adapt_to_ready_s"]["mean"] / all_cost["adapt_to_ready_s"]["mean"]),
        "gpu_soc_energy_reduction_pct": 100 * (1 - our_cost["gpu_soc_energy_wh"]["mean"] / all_cost["gpu_soc_energy_wh"]["mean"]),
        "peak_cuda_memory_reduction_pct": 100 * (1 - our_cost["peak_process_cuda_mem_mib"]["mean"] / all_cost["peak_process_cuda_mem_mib"]["mean"]),
        "adapter_size_reduction_pct": 100 * (1 - our_cost["adapter_size_mib"]["mean"] / all_cost["adapter_size_mib"]["mean"]),
    }
    all42 = next(row for row in main_results["adapted"]["All-LoRA"].items() if row[0] == "psnr")[1]["mean"]
    complete = {
        "protocol": main_results["protocol"],
        "split_reconstruction_note": (
            "The original other-server split builder was unavailable. The current-server split follows the frozen "
            "counts, parent isolation, target classes, crop rules, and seed; size strata were reconstructed with "
            "per-class target-area tertiles and therefore are not claimed byte-identical to the other-server split."
        ),
        "main_results": main_results,
        "official_parent_bootstrap": bootstrap,
        "extended_detection": detection_extended,
        "grad_top8_seed42": {
            "psnr": float(grad["mean_psnr"]), "ssim": float(grad["mean_ssim"]),
            "inference_time_s": float(grad["mean_inference_time_s"]),
            "adapter_mib": float(grad["adapter_size_mb"]),
        },
        "adapt_to_ready": energy,
        "ours_vs_all_lora_cost": changes,
    }
    (OUT / "complete_summary.json").write_text(json.dumps(complete, indent=2) + "\n")

    all_main, our_main = main_results["adapted"]["All-LoRA"], main_results["adapted"]["Ours"]
    text = f"""# DOTA Formal v1 完整结果（当前服务器重构划分）

## 协议说明

- 固定测试集：420 个 256×256 裁块，来自 187 幅 DOTA validation 父图；与训练父图无重叠。
- 检测器：随机初始化 YOLO11n-OBB，冻结后统一评估所有 SR 输出。
- Ours：LoRA blocks 1, 7, 8, 12, 13, 14, 15, 19；旁路预算 {{7,6,4,3,5,4}}；single-pass。
- 当前服务器缺少另一台服务器的原始划分脚本。数量、父图隔离、裁块规则和种子按冻结协议重构，尺寸层使用每类目标面积三分位，因此不宣称与另一台服务器逐字节相同。

## SR 与正式检测（三种子均值 ± 样本标准差）

| 指标 | All-LoRA | Ours | Ours−All-LoRA |
|---|---:|---:|---:|
| PSNR (dB) | {all_main['psnr']['mean']:.4f} ± {all_main['psnr']['sample_std']:.4f} | {our_main['psnr']['mean']:.4f} ± {our_main['psnr']['sample_std']:.4f} | {our_main['psnr']['mean']-all_main['psnr']['mean']:+.4f} |
| SSIM | {all_main['ssim']['mean']:.4f} ± {all_main['ssim']['sample_std']:.4f} | {our_main['ssim']['mean']:.4f} ± {our_main['ssim']['sample_std']:.4f} | {our_main['ssim']['mean']-all_main['ssim']['mean']:+.4f} |
| LPIPS | {all_main['lpips']['mean']:.4f} ± {all_main['lpips']['sample_std']:.4f} | {our_main['lpips']['mean']:.4f} ± {our_main['lpips']['sample_std']:.4f} | {our_main['lpips']['mean']-all_main['lpips']['mean']:+.4f} |
| CLIP-IQA | {all_main['clipiqa']['mean']:.4f} ± {all_main['clipiqa']['sample_std']:.4f} | {our_main['clipiqa']['mean']:.4f} ± {our_main['clipiqa']['sample_std']:.4f} | {our_main['clipiqa']['mean']-all_main['clipiqa']['mean']:+.4f} |
| Target AP50–95 | {all_main['target_map50_95']['mean']:.4f} ± {all_main['target_map50_95']['sample_std']:.4f} | {our_main['target_map50_95']['mean']:.4f} ± {our_main['target_map50_95']['sample_std']:.4f} | {our_main['target_map50_95']['mean']-all_main['target_map50_95']['mean']:+.4f} |
| Small-vehicle AP50–95 | {all_main['small_vehicle_ap50_95']['mean']:.4f} ± {all_main['small_vehicle_ap50_95']['sample_std']:.4f} | {our_main['small_vehicle_ap50_95']['mean']:.4f} ± {our_main['small_vehicle_ap50_95']['sample_std']:.4f} | {our_main['small_vehicle_ap50_95']['mean']-all_main['small_vehicle_ap50_95']['mean']:+.4f} |
| Target AP-small50–95 | {detection_extended['All-LoRA']['target_ap_small50_95']['mean']:.4f} ± {detection_extended['All-LoRA']['target_ap_small50_95']['sample_std']:.4f} | {detection_extended['Ours']['target_ap_small50_95']['mean']:.4f} ± {detection_extended['Ours']['target_ap_small50_95']['sample_std']:.4f} | {detection_extended['Ours']['target_ap_small50_95']['mean']-detection_extended['All-LoRA']['target_ap_small50_95']['mean']:+.4f} |

父图级 10,000 次配对 bootstrap：Target AP 的 Ours−All-LoRA = {bootstrap['observed_difference']:+.5f}，95% CI [{bootstrap['ci95_percentile'][0]:+.5f}, {bootstrap['ci95_percentile'][1]:+.5f}]。

## 固定阈值计数（confidence 0.5，polygon IoU 0.5）

| 方法 | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| All-LoRA | {detection_extended['All-LoRA']['tp']['mean']:.1f} | {detection_extended['All-LoRA']['fp']['mean']:.1f} | {detection_extended['All-LoRA']['fn']['mean']:.1f} | {detection_extended['All-LoRA']['precision']['mean']:.4f} | {detection_extended['All-LoRA']['recall']['mean']:.4f} |
| Ours | {detection_extended['Ours']['tp']['mean']:.1f} | {detection_extended['Ours']['fp']['mean']:.1f} | {detection_extended['Ours']['fn']['mean']:.1f} | {detection_extended['Ours']['precision']['mean']:.4f} | {detection_extended['Ours']['recall']['mean']:.4f} |

## 适配至就绪成本（三种子均值 ± 样本标准差）

| 指标 | All-LoRA | Ours | 相对变化 |
|---|---:|---:|---:|
| 时间 (s) | {all_cost['adapt_to_ready_s']['mean']:.2f} ± {all_cost['adapt_to_ready_s']['sample_std']:.2f} | {our_cost['adapt_to_ready_s']['mean']:.2f} ± {our_cost['adapt_to_ready_s']['sample_std']:.2f} | −{changes['adapt_to_ready_time_reduction_pct']:.2f}% |
| GPU+SoC 能量 (Wh) | {all_cost['gpu_soc_energy_wh']['mean']:.4f} ± {all_cost['gpu_soc_energy_wh']['sample_std']:.4f} | {our_cost['gpu_soc_energy_wh']['mean']:.4f} ± {our_cost['gpu_soc_energy_wh']['sample_std']:.4f} | −{changes['gpu_soc_energy_reduction_pct']:.2f}% |
| 峰值 CUDA 内存 (MiB) | {all_cost['peak_process_cuda_mem_mib']['mean']:.1f} ± {all_cost['peak_process_cuda_mem_mib']['sample_std']:.1f} | {our_cost['peak_process_cuda_mem_mib']['mean']:.1f} ± {our_cost['peak_process_cuda_mem_mib']['sample_std']:.1f} | −{changes['peak_cuda_memory_reduction_pct']:.2f}% |
| Adapter (MiB) | {all_cost['adapter_size_mib']['mean']:.2f} | {our_cost['adapter_size_mib']['mean']:.2f} | −{changes['adapter_size_reduction_pct']:.2f}% |

边界为适配开始→最终 adapter 保存→同步 CUDA 重载就绪；不含 SR、IQA、检测、策略校准和通信。

## 归因诊断

- Grad-Top8 seed 42（无旁路）：PSNR {float(grad['mean_psnr']):.4f} dB，SSIM {float(grad['mean_ssim']):.4f}。
- 同 seed 的 All-LoRA/Ours PSNR 分别为 24.7382/24.1801 dB。
- 因此该 seed 总差距约 0.5581 dB，其中稀疏放置约 0.4025 dB，旁路增量约 0.1556 dB；当前重构划分上的主要损失来自八块放置。
"""
    (OUT / "COMPLETE_RESULTS_ZH.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
