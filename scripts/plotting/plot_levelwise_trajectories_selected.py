from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from model_plot_styles import MODEL_COLORS, SELECTED_MODEL_MARKERS


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "model_level_metrics_updated.csv"
OUT_PNG = ROOT / "figures" / "fig3_levelwise_trajectories.png"
OUT_PDF = ROOT / "figures" / "fig3_levelwise_trajectories_selected.pdf"


# Models are selected to illustrate distinct trajectories, not to estimate group means.
MODEL_STYLES = {
    "GPT-5.4": {"color": MODEL_COLORS["GPT-5.4"], "marker": SELECTED_MODEL_MARKERS["GPT-5.4"]},
    "Qwen3.5-35B": {"color": MODEL_COLORS["Qwen3.5-35B-A3B"], "marker": SELECTED_MODEL_MARKERS["Qwen3.5-35B-A3B"]},
    "Qwen2.5-Inst.": {"color": MODEL_COLORS["Qwen2.5-Instruct"], "marker": SELECTED_MODEL_MARKERS["Qwen2.5-Instruct"]},
    "ChemDFM-v2": {"color": MODEL_COLORS["ChemDFM-v2"], "marker": SELECTED_MODEL_MARKERS["ChemDFM-v2"]},
    "ChemDFM-R": {"color": MODEL_COLORS["ChemDFM-R"], "marker": SELECTED_MODEL_MARKERS["ChemDFM-R"]},
    "Chem-R": {"color": MODEL_COLORS["Chem-R"], "marker": SELECTED_MODEL_MARKERS["Chem-R"]},
}


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 6.7,
        "axes.linewidth": 0.8,
        "figure.dpi": 150,
        "savefig.dpi": 500,
    }
)


raw = pd.read_csv(DATA)
df = raw[
    raw["level"].isin([0, 1, 2, 3])
    & raw["model_short"].isin(MODEL_STYLES)
].copy()
df["JS"] = df["AC"]

metrics = [
    ("CC", "Chemical correctness (CC)"),
    ("IF", "Instruction following (IF)"),
    ("JS", "Joint success (JS)"),
]

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.38), sharex=True, sharey=True)

for ax, (metric, title) in zip(axes, metrics):
    for model, style in MODEL_STYLES.items():
        mdf = df[df["model_short"] == model].sort_values("level")
        levels = mdf["level"].to_numpy()
        values = mdf[metric].to_numpy()

        # L0 is the core-task baseline; L1--L3 are the constrained levels.
        ax.plot(
            levels[:2],
            values[:2],
            color=style["color"],
            linewidth=1.5,
            linestyle=(0, (2.5, 1.7)),
            alpha=0.78,
            zorder=2,
        )
        ax.plot(
            levels[1:],
            values[1:],
            color=style["color"],
            linewidth=1.85,
            solid_capstyle="round",
            zorder=3,
        )
        ax.scatter(
            levels[1:],
            values[1:],
            s=23,
            marker=style["marker"],
            facecolor=style["color"],
            edgecolor="white",
            linewidth=0.45,
            zorder=4,
        )
        ax.scatter(
            levels[0],
            values[0],
            s=23,
            marker=style["marker"],
            facecolor="white",
            edgecolor=style["color"],
            linewidth=1.0,
            zorder=4,
        )

    ax.text(
        0.5,
        1.045,
        title,
        transform=ax.transAxes,
        fontsize=9.5,
        ha="center",
        va="bottom",
        clip_on=False,
    )
    ax.set_xlim(-0.15, 3.15)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["L0", "L1", "L2", "L3"])
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.75)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Mean score")
for label, ax in zip(["a", "b", "c"], axes):
    ax.text(
        -0.075,
        1.045,
        label,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        clip_on=False,
    )

handles = [
    Line2D(
        [0],
        [0],
        color=style["color"],
        linewidth=1.75,
        marker=style["marker"],
        markerfacecolor=style["color"],
        markeredgecolor="white",
        markeredgewidth=0.45,
        markersize=4.7,
        label=model,
    )
    for model, style in MODEL_STYLES.items()
]
fig.legend(
    handles=handles,
    loc="lower center",
    ncol=6,
    frameon=False,
    columnspacing=0.95,
    handlelength=2.0,
    bbox_to_anchor=(0.5, 0.022),
)
fig.tight_layout(rect=(0, 0.085, 1, 0.985), w_pad=1.05)

OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PNG, bbox_inches="tight")
fig.savefig(OUT_PDF, bbox_inches="tight")
print(OUT_PNG)
print(OUT_PDF)
