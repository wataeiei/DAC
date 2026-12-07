from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = Path(__file__).resolve().parent
rows = {r["method"]: r for r in csv.DictReader((OUT / "aid_combined_data.csv").open())}


def value(method, key):
    return float(rows[method][key])


comparisons = [
    ("Controller\noverhead", "Grad-Top8", "Controller-B0",
     "Grad-Top8", "Controller-B0"),
    ("Noise-conditioned\nselection", "Static-B8", "Dynamic-B8",
     "Static-B8", "Dynamic-B8"),
    ("Final-policy\nbypass", "Controller-B0", "Ours",
     "Controller-B0", "Ours"),
    ("External\nbaseline", "LCSB (port)", "Ours",
     "LCSB", "Ours"),
]

plt.rcParams.update({
    "font.family": "Nimbus Roman",
    "font.size": 6.2,
    "font.weight": "normal",
    "axes.labelweight": "normal",
    "axes.labelsize": 6.5,
    "xtick.labelsize": 5.1,
    "ytick.labelsize": 5.4,
    "axes.linewidth": .55,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(2, 1, figsize=(3.15, 2.38))
fig.subplots_adjust(left=.145, right=.985, bottom=.13, top=.90, hspace=.51)

centers = [0, 1.38, 2.76, 4.14]
width = .46
x_ref = [c-width/2 for c in centers]
x_cmp = [c+width/2 for c in centers]
method_ticks = [x for pair in zip(x_ref, x_cmp) for x in pair]
method_labels = [name for comp in comparisons for name in comp[3:5]]


def draw_panel(ax, mean_key, std_key, ylabel, ylim, value_fmt, delta_kind):
    ref = [value(r, mean_key) for _, r, _, _, _ in comparisons]
    cmp = [value(m, mean_key) for _, _, m, _, _ in comparisons]
    ref_std = [value(r, std_key) for _, r, _, _, _ in comparisons]
    cmp_std = [value(m, std_key) for _, _, m, _, _ in comparisons]

    ax.bar(x_ref, ref, width, color="#9CA6B3", edgecolor="#707A87",
           linewidth=.55, yerr=ref_std, capsize=1.5,
           error_kw={"elinewidth": .65, "capthick": .65}, label="Reference", zorder=3)
    ax.bar(x_cmp, cmp, width, color="#4C86D9", edgecolor="#2F5E9D",
           linewidth=.55, yerr=cmp_std, capsize=1.5,
           error_kw={"elinewidth": .65, "capthick": .65}, label="Compared", zorder=3)

    span = ylim[1] - ylim[0]
    for i, (c, rv, cv) in enumerate(zip(centers, ref, cmp)):
        # Exact values sit inside the bars, leaving the space above for deltas.
        ax.text(x_ref[i], rv - .075*span, value_fmt.format(rv),
                ha="center", va="top", fontsize=4.8, color="white",
                fontweight="normal")
        ax.text(x_cmp[i], cv - .075*span, value_fmt.format(cv),
                ha="center", va="top", fontsize=4.8, color="white",
                fontweight="normal")

        if delta_kind == "time":
            delta = 100 * (rv-cv) / rv
            label = f"−{delta:.1f}%"
            color = "#168553"
        else:
            delta = cv-rv
            label = f"{delta:+.2f} pp"
            color = "#168553" if delta >= 0 else "#A05A42"
        y = max(rv + ref_std[i], cv + cmp_std[i]) + .035*span
        ax.text(c, min(y, ylim[1]-.06*span), label, ha="center", va="bottom",
                fontsize=5.15, color=color, fontweight="normal")

    # Pair titles sit above the plotting area to avoid competing with values.
    for c, title in zip(centers, [c[0] for c in comparisons]):
        ax.text(c, 1.008, title, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=4.6, fontweight="normal",
                linespacing=.9)

    ax.set_xlim(-.58, 4.72)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_xticks(method_ticks, method_labels)
    ax.tick_params(axis="x", labelsize=4.65, pad=2)
    plt.setp(ax.get_xticklabels(), rotation=23, ha="right",
             rotation_mode="anchor")
    ax.grid(axis="y", color="#D9DEE5", linewidth=.42)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


draw_panel(axes[0], "time_mean_s", "time_std_s", "Adaptation time (s)",
           (0, 790), "{:.0f}", "time")
draw_panel(axes[1], "top1_mean_pct", "top1_std_pct", "Top-1 (%)",
           (79.8, 82.45), "{:.2f}", "quality")

axes[0].legend(loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(.50, 1.18), fontsize=5.7,
               handlelength=1.1, handletextpad=.3, columnspacing=.8,
               borderaxespad=0)
axes[0].text(-.09, .94, "(a)", transform=axes[0].transAxes,
             fontsize=6.4, fontweight="normal")
axes[1].text(-.09, .94, "(b)", transform=axes[1].transAxes,
             fontsize=6.4, fontweight="normal")

fig.savefig(OUT / "aid_comparison_single_column.pdf", bbox_inches="tight", pad_inches=.025)
fig.savefig(OUT / "aid_comparison_single_column.png", dpi=500,
            bbox_inches="tight", pad_inches=.025)
plt.close(fig)
