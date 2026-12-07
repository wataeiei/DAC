from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm


OUT = Path(__file__).resolve().parent

DOMAINS = ["UCM", "AID", "NWPU"]
ANCHORS = [0.05, 0.20, 0.40, 0.60, 0.80, 0.95]
MODELS = ["DiT4SR-Q", "TSD-SR", "Inf-DiT", "DiT-SR", "SD3-Medium", "PixArt-alpha"]
MODEL_LABELS = ["DiT4SR", "TSD-SR", "Inf-DiT", "DiT-SR", "SD3-Med.", "PixArt-α"]
COLORS = {
    "DiT4SR-Q": "#3377B8", "TSD-SR": "#F07A3A", "Inf-DiT": "#2A9668",
    "DiT-SR": "#8A5CA8", "SD3-Medium": "#8A7D27", "PixArt-alpha": "#3AA6A0",
}
DOMAIN_COLORS = {"UCM": "#3377B8", "AID": "#F07A3A", "NWPU": "#2A9668"}


def topk_mask(matrix, k=8):
    mask = np.zeros_like(matrix, dtype=bool)
    for i, row in enumerate(matrix):
        mask[i, np.argsort(row)[-k:]] = True
    return mask


def heatmap(ax, matrix, row_labels, cmap, norm, panel, marker_mask, marker="o",
            action=None, action_color="#216E4E"):
    im = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)
    yy, xx = np.where(marker_mask)
    if marker == "o":
        ax.scatter(xx, yy, s=8.2, marker="o", facecolors="none",
                   edgecolors="#20252B", linewidths=0.45)
    else:
        ax.scatter(xx, yy, s=12, marker="X", facecolors="white",
                   edgecolors="#20252B", linewidths=0.45)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.set_xticklabels(["0", "4", "8", "12", "16", "20", "23"])
    ax.set_title(panel, loc="left", fontweight="normal", pad=2)
    if action:
        ax.text(0.992, 0.94, action, transform=ax.transAxes, ha="right", va="top",
                fontsize=4.5, fontweight="normal", color=action_color,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white",
                          edgecolor="none", alpha=0.86))
    ax.tick_params(length=2.2, pad=1.3)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
    return im


def main():
    raw = pd.read_csv(OUT / "normalized_importance_by_anchor.csv")
    domain_summary = pd.read_csv(OUT / "block_importance_summary.csv")
    block = pd.read_csv(OUT / "cross_model_block_summary.csv")
    bypass = pd.read_csv(
        OUT / "threshold_selection_source.csv"
    )

    domain_matrix = np.vstack([
        raw[raw.domain == domain].groupby("block_index").importance.mean().reindex(range(24)).to_numpy()
        for domain in DOMAINS
    ]) * 24
    # Panel (b) uses the final UCM calibration scores and executable masks.
    noise_matrix = np.vstack([
        raw[(raw.domain == "UCM") & np.isclose(raw.noise_ratio, anchor)]
        .groupby("block_index").importance.mean().reindex(range(24)).to_numpy()
        for anchor in ANCHORS
    ]) * 24
    bypass_mask = np.zeros((len(ANCHORS), 24), dtype=bool)
    for i, anchor in enumerate(ANCHORS):
        q = bypass[np.isclose(bypass.noise, anchor)]
        bypass_mask[i, q.loc[q.bypassed.astype(bool), "block"].astype(int).to_numpy()] = True

    plt.rcParams.update({
        "font.family": "Nimbus Roman", "font.size": 7.0,
        "font.weight": "normal", "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "axes.titlesize": 7.0, "axes.labelsize": 7.0,
        "xtick.labelsize": 6.1, "ytick.labelsize": 6.2,
        "legend.fontsize": 4.3, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(3.48, 4.24))
    gs = fig.add_gridspec(4, 1, height_ratios=[0.68, 1.20, 0.11, 1.38], hspace=0.52)

    bounds = [0.4, 0.7, 0.9, 1.1, 1.3, 1.7, 1.9]
    cmap = plt.get_cmap("RdBu_r", len(bounds) - 1)
    norm = BoundaryNorm(bounds, cmap.N, clip=True)

    ax_a = fig.add_subplot(gs[0])
    im = heatmap(ax_a, domain_matrix, DOMAINS, cmap, norm, "(a)",
                 topk_mask(domain_matrix), "o", "KEEP PLACEMENT", "#216E4E")
    ax_a.set_xlabel("Block index", labelpad=1)

    ax_b = fig.add_subplot(gs[1])
    heatmap(ax_b, noise_matrix, [f"{x:.2f}" for x in ANCHORS], cmap, norm,
            "(b)", bypass_mask, "X", "RECALIBRATE BYPASS", "#B45309")
    ax_b.set_xlabel("Block index", labelpad=1)
    ax_b.set_ylabel("Noise ratio σ", labelpad=2)

    cax = fig.add_subplot(gs[2])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0.4, 0.8, 1.0, 1.3, 1.7])
    cb.ax.set_xticklabels(["≤ 0.4×", "0.8×", "1×", "1.3×", "≥ 1.7×"])
    cb.ax.tick_params(length=1.8, pad=1, labelsize=5.6)
    cb.set_label("Relative importance", fontsize=5.8, labelpad=1)

    bottom = gs[3].subgridspec(2, 2, height_ratios=[0.22, 1.0], hspace=0.14,
                               wspace=0.42)
    legend_c = fig.add_subplot(bottom[0, 0])
    legend_c.axis("off")
    ax_c = fig.add_subplot(bottom[1, 0])
    for model, label in zip(MODELS, MODEL_LABELS):
        q = block[block.model == model].sort_values("depth").copy()
        win = max(1, round(len(q) / 12))
        y = q.mean_importance.rolling(win, center=True, min_periods=1).mean() * 100
        ax_c.plot(q.depth, y, lw=0.95, color=COLORS[model], label=label)
    ax_c.axvline(1 / 3, color="#AAB2BA", ls="--", lw=0.55)
    ax_c.axvline(2 / 3, color="#AAB2BA", ls="--", lw=0.55)
    ax_c.set_xlim(-0.02, 1.02)
    ax_c.set_xlabel("Normalized depth", labelpad=1)
    ax_c.set_ylabel("Importance (%)", labelpad=1)
    ax_c.set_title("(c)", loc="left", fontweight="normal", pad=1)
    handles_c, labels_c = ax_c.get_legend_handles_labels()
    legend_c.legend(handles_c, labels_c, frameon=False, ncol=3,
                    loc="center", handlelength=1.1, handletextpad=0.22,
                    columnspacing=0.48, borderaxespad=0, fontsize=4.2)
    ax_c.grid(axis="y", color="#D9E0E6", lw=0.4)
    ax_c.tick_params(length=2, pad=1, labelsize=5.2)

    legend_d = fig.add_subplot(bottom[0, 1])
    legend_d.axis("off")
    ax_d = fig.add_subplot(bottom[1, 1])
    for domain in DOMAINS:
        q = domain_summary[domain_summary.domain == domain].sort_values("block_index")
        ax_d.plot(q.block_index, q.mean_importance * 100, lw=1.0, marker="o", ms=1.6,
                  markevery=4, color=DOMAIN_COLORS[domain], label=domain)
    ax_d.set_xlim(0, 23)
    ax_d.set_xticks([0, 6, 12, 18, 23])
    ax_d.set_ylim(2.0, 7.1)
    ax_d.set_xlabel("Block index", labelpad=1)
    ax_d.set_ylabel("Importance (%)", labelpad=1)
    ax_d.set_title("(d) DiT4SR", loc="left", fontweight="normal", pad=1, fontsize=6.4)
    handles_d, labels_d = ax_d.get_legend_handles_labels()
    legend_d.legend(handles_d, labels_d, frameon=False, ncol=3, loc="center",
                    handlelength=1.0, handletextpad=0.18, columnspacing=0.4,
                    borderaxespad=0, fontsize=4.2)
    ax_d.grid(axis="y", color="#D9E0E6", lw=0.4)
    ax_d.tick_params(length=2, pad=1, labelsize=5.2)

    for ax in (ax_c, ax_d):
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)

    fig.subplots_adjust(left=0.19, right=0.985, top=0.982, bottom=0.09)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"online_calibration_evidence_clean_single_column.{ext}",
                    dpi=450, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


if __name__ == "__main__":
    main()
