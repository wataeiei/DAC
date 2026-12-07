#!/usr/bin/env python3
"""Compact, horizontal single-column DOTA utility and cost figure."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent
DATA = json.loads((OUT / "complete_summary.json").read_text())
MAIN = DATA["main_results"]
COST = DATA["adapt_to_ready"]

BLUE = "#4C86D9"
ORANGE = "#E9A000"
GREEN = "#2A9D55"
GRAY = "#8A95A5"


def detection_values():
    det, adapted = MAIN["deterministic"], MAIN["adapted"]
    target = np.array([
        det["HR"]["target_map50_95"], det["Bicubic"]["target_map50_95"],
        det["Base-DiT4SR"]["target_map50_95"],
        adapted["All-LoRA"]["target_map50_95"]["mean"],
        adapted["Ours"]["target_map50_95"]["mean"],
    ])
    small = np.array([
        det["HR"]["small_vehicle_ap50_95"], det["Bicubic"]["small_vehicle_ap50_95"],
        det["Base-DiT4SR"]["small_vehicle_ap50_95"],
        adapted["All-LoRA"]["small_vehicle_ap50_95"]["mean"],
        adapted["Ours"]["small_vehicle_ap50_95"]["mean"],
    ])
    overall = np.array([
        det["HR"]["overall_map50_95"], det["Bicubic"]["overall_map50_95"],
        det["Base-DiT4SR"]["overall_map50_95"],
        adapted["All-LoRA"]["overall_map50_95"]["mean"],
        adapted["Ours"]["overall_map50_95"]["mean"],
    ])
    target_err = np.array([0, 0, 0,
        adapted["All-LoRA"]["target_map50_95"]["sample_std"],
        adapted["Ours"]["target_map50_95"]["sample_std"]])
    small_err = np.array([0, 0, 0,
        adapted["All-LoRA"]["small_vehicle_ap50_95"]["sample_std"],
        adapted["Ours"]["small_vehicle_ap50_95"]["sample_std"]])
    overall_err = np.array([0, 0, 0,
        adapted["All-LoRA"]["overall_map50_95"]["sample_std"],
        adapted["Ours"]["overall_map50_95"]["sample_std"]])
    return target, small, overall, target_err, small_err, overall_err


def main():
    plt.rcParams.update({
        "font.family": "Nimbus Roman", "font.size": 6.4,
        "font.weight": "normal", "axes.labelweight": "normal",
        "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Roman",
        "mathtext.it": "Nimbus Roman:italic", "mathtext.bf": "Nimbus Roman:bold",
        "axes.labelsize": 6.5, "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
        "legend.fontsize": 5.3, "axes.linewidth": 0.65,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, (ax, cost_ax) = plt.subplots(
        1, 2, figsize=(3.5, 1.72), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    fig.subplots_adjust(left=.10, right=.94, bottom=.22, top=.94, wspace=.43)

    # (a) Detection utility.
    target, small, overall, target_err, small_err, overall_err = detection_values()
    x = np.arange(5); width = .36
    ax.axvspan(2.55, 4.45, color="#F2F3F5", zorder=0)
    b1 = ax.bar(x-width/2, target, width, yerr=target_err, color=BLUE,
                edgecolor="white", linewidth=.35, capsize=1.0, label="Target AP", zorder=3)
    b2 = ax.bar(x+width/2, small, width, yerr=small_err, color=ORANGE,
                edgecolor="white", linewidth=.35, capsize=1.0, label="SV AP", zorder=3)
    ax2 = ax.twinx()
    line = ax2.errorbar(x, overall, yerr=overall_err, color=GREEN, marker="o",
                        markerfacecolor="white", markeredgewidth=.65, linewidth=.8,
                        markersize=2.5, capsize=1.0, label=r"mAP$_{50:95}$", zorder=5)
    ax.set_ylim(.40, .76); ax2.set_ylim(.18, .35)
    ax.set_ylabel(r"Target AP$_{50:95}$", labelpad=2)
    ax2.set_ylabel("Overall mAP", color=GREEN, labelpad=0, fontsize=5.8)
    ax.set_xticks(x, ["HR", "Bic.", "Base", "All", "Ours"])
    ax.grid(axis="y", color="#D9DEE3", linewidth=.35); ax.set_axisbelow(True)
    ax2.tick_params(axis="y", colors=GREEN, width=.5, length=2, pad=1.0,
                    labelsize=5.2)
    ax.tick_params(width=.5, length=2, pad=1.5)
    ax.legend([b1, b2, line], ["Target AP", "SV AP", r"mAP$_{50:95}$"],
              loc="upper center", bbox_to_anchor=(.5, 1.01), ncol=3,
              frameon=False, handlelength=.9, columnspacing=.55, handletextpad=.25,
              prop={"size": 5.3, "weight": "normal"})

    # (b) Adaptation-to-ready cost.
    labels = ["Time", "Energy", "CUDA", "Adapter\nsize"]
    keys = ["adapt_to_ready_s", "gpu_soc_energy_wh", "peak_process_cuda_mem_mib", "adapter_size_mib"]
    all_values = np.array([COST["All-LoRA"][key]["mean"] for key in keys])
    our_values = np.array([COST["Ours"][key]["mean"] for key in keys])
    all_std = np.array([COST["All-LoRA"][key]["sample_std"] for key in keys])
    our_std = np.array([COST["Ours"][key]["sample_std"] for key in keys])
    all_rel = np.full(4, 100.); our_rel = our_values / all_values * 100
    all_err = all_std / all_values * 100; our_err = our_std / all_values * 100
    x = np.arange(4); width = .34
    cost_ax.bar(x-width/2, all_rel, width, yerr=all_err, color=GRAY,
                edgecolor="white", linewidth=.35, capsize=1.0, label="All-LoRA", zorder=3)
    cost_ax.bar(x+width/2, our_rel, width, yerr=our_err, color=BLUE,
                edgecolor="white", linewidth=.35, capsize=1.0, label="Ours", zorder=3)
    for xi, value in zip(x, our_rel):
        cost_ax.text(xi+width/2, value+3.0, f"−{100-value:.1f}%", ha="center",
                     va="bottom", fontsize=5.1, fontweight="normal", color=GREEN)
    cost_ax.set_ylim(0, 112); cost_ax.set_yticks([0, 50, 100])
    cost_ax.set_ylabel("Relative cost (%)", labelpad=2)
    cost_ax.yaxis.set_label_position("right")
    cost_ax.set_xticks(x, labels)
    cost_ax.grid(axis="y", color="#D9DEE3", linewidth=.35); cost_ax.set_axisbelow(True)
    cost_ax.tick_params(width=.5, length=2, pad=1.5)
    cost_ax.tick_params(axis="y", labelsize=5.2)
    cost_ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.01), ncol=2,
                   frameon=False, handlelength=.9, columnspacing=.7, handletextpad=.25,
                   prop={"size": 5.3, "weight": "normal"})
    for label in cost_ax.get_xticklabels():
        label.set_fontsize(5.2)

    for current_ax in (ax, ax2, cost_ax):
        for label in current_ax.get_xticklabels() + current_ax.get_yticklabels():
            label.set_fontweight("normal")
    fig.text(.315, .055, "(a)", ha="center", fontsize=6.5, fontweight="normal")
    fig.text(.745, .055, "(b)", ha="center", fontsize=6.5, fontweight="normal")
    fig.savefig(OUT / "dota_formal_v1_utility_cost.pdf")
    fig.savefig(OUT / "dota_formal_v1_utility_cost.png", dpi=500)
    plt.close(fig)


if __name__ == "__main__":
    main()
