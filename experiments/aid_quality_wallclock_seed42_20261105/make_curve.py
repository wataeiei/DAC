#!/usr/bin/env python3
import csv
from pathlib import Path

import matplotlib.pyplot as plt


OUT = Path("paper_results/aid_quality_wallclock_seed42_20261105")
OUT.mkdir(parents=True, exist_ok=True)

rows = [
    dict(method="All-LoRA", step=250, wall_time_s=232.89939631556626,
         psnr=23.180174559294855, ssim=0.528340323375804,
         lpips=0.2880652216928346, clipiqa=0.6079787093259039,
         top1=81.42857142857143),
    dict(method="All-LoRA", step=500, wall_time_s=464.44951248029247,
         psnr=23.593968592724952, ssim=0.537800992954345,
         lpips=0.2825725516393071, clipiqa=0.6335142581945374,
         top1=81.19047619047619),
    dict(method="All-LoRA", step=650, wall_time_s=603.3785090337042,
         psnr=23.482554803583653, ssim=0.532846056208724,
         lpips=0.2741238100365514, clipiqa=0.6545762950820583,
         top1=83.0952380952381),
    dict(method="Ours", step=250, wall_time_s=155.25747583876364,
         psnr=22.719846421896943, ssim=0.5265243769401595,
         lpips=0.3045523889008023, clipiqa=0.5559125414916447,
         top1=78.33333333333333),
    dict(method="Ours", step=500, wall_time_s=309.4995833947323,
         psnr=23.47473145655445, ssim=0.5370585702359676,
         lpips=0.2885453979351691, clipiqa=0.5942332401516892,
         top1=81.66666666666667),
    dict(method="Ours", step=750, wall_time_s=465.20095255045453,
         psnr=23.639427839224364, ssim=0.5375888213870071,
         lpips=0.28831596473852794, clipiqa=0.6170191195039522,
         top1=80.71428571428572),
    dict(method="Ours", step=1000, wall_time_s=620.1202296626288,
         psnr=23.676617200025156, ssim=0.5378544680419423,
         lpips=0.2890978730150631, clipiqa=0.6197078115173749,
         top1=80.23809523809524),
]

fields = ["method", "step", "wall_time_s", "psnr", "ssim", "lpips", "clipiqa", "top1"]
with (OUT / "quality_wallclock_seed42.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

colors = {"All-LoRA": "#6C7A89", "Ours": "#3478C9"}
markers = {"All-LoRA": "o", "Ours": "*"}
panels = [
    ("psnr", "PSNR (dB) ↑", "(a) Distortion fidelity"),
    ("lpips", "LPIPS ↓", "(b) Perceptual distance"),
    ("top1", "Top-1 (%) ↑", "(c) Semantic utility"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
})
fig, axes = plt.subplots(3, 1, figsize=(3.45, 5.85), sharex=True)

for ax, (key, ylabel, title) in zip(axes, panels):
    for method in ("All-LoRA", "Ours"):
        data = sorted((r for r in rows if r["method"] == method), key=lambda r: r["wall_time_s"])
        xs = [r["wall_time_s"] for r in data]
        ys = [r[key] for r in data]
        ax.plot(xs, ys, color=colors[method], marker=markers[method],
                markersize=5.2 if method == "All-LoRA" else 7.2,
                linewidth=1.5, label=method, zorder=3)
        for r in data:
            dx, dy, ha, va = 0, 5, "center", "bottom"
            # Keep labels for the matched pair distinct and move labels of
            # top-edge points into their panels.
            if method == "All-LoRA" and r["step"] == 500:
                dx, ha = -4, "right"
            if method == "Ours" and r["step"] == 750:
                dx, ha = 4, "left"
            if (key == "lpips" and method == "Ours" and r["step"] == 250) or \
               (key == "top1" and method == "All-LoRA" and r["step"] == 650):
                dy, va = -6, "top"
            ax.annotate(str(r["step"]), (r["wall_time_s"], r[key]),
                        xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=6.7,
                        color=colors[method])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold", pad=3)
    ax.grid(True, color="#DDE3EA", linewidth=0.65, alpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.10)

# Emphasize the measured matched-time pair without adding a full-height guide line.
for ax, key in zip(axes, ("psnr", "lpips", "top1")):
    for method, step in (("All-LoRA", 500), ("Ours", 750)):
        r = next(x for x in rows if x["method"] == method and x["step"] == step)
        ax.scatter(r["wall_time_s"], r[key], s=62, facecolors="none",
                   edgecolors="#222222", linewidths=0.9, zorder=4)

axes[0].annotate("matched at 465 s\nPSNR +0.045 dB",
                 xy=(465.2, 23.6394), xytext=(180, 23.68),
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
                 fontsize=6.5, ha="left", va="top",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#B8C0C8", lw=0.7))

axes[0].legend(loc="lower right", frameon=True, framealpha=0.95, ncol=2)
axes[-1].set_xlabel("Measured cumulative adaptation time (s)")
axes[-1].set_xlim(130, 645)
fig.tight_layout(h_pad=0.75)
fig.savefig(OUT / "quality_wallclock_curve_seed42.pdf", bbox_inches="tight")
fig.savefig(OUT / "quality_wallclock_curve_seed42.png", dpi=300, bbox_inches="tight")
print(OUT / "quality_wallclock_seed42.csv")
print(OUT / "quality_wallclock_curve_seed42.pdf")
