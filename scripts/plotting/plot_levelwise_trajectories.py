from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = (
    Path("D:/IF_benchmark_construct")
    / "\u5b50Agent\u547d\u4ee4\u5305"
    / "chemif_manuscript_revision_package_05132205"
    / "chemif_manuscript_boundary_revision_final"
    / "data"
    / "model_level_metrics_updated.csv"
)
OUT = ROOT / "figures" / "fig3_levelwise_trajectories.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.8,
    "figure.dpi": 150,
    "savefig.dpi": 500,
})

raw = pd.read_csv(DATA)
df = raw[raw["level"].isin([0, 1, 2, 3])].copy()
df["JS"] = df["AC"]


def broad_group(group: str) -> str:
    """Use broad groups so the figure reads as a pattern summary, not a ranking."""
    if group == "frontier_general":
        return "Frontier general"
    if group in {"general_reasoning", "general_instruct", "general_base"}:
        return "Other general"
    if group == "chemistry_domain":
        return "Chemistry-specialized"
    return group


df["broad_group"] = df["model_group"].map(broad_group)

palette = {
    "Frontier general": "#2B6CB0",
    "Other general": "#2F855A",
    "Chemistry-specialized": "#C05621",
}
metrics = [
    ("CC", "Chemical correctness (CC)"),
    ("IF", "Instruction following (IF)"),
    ("JS", "Joint success (JS)"),
]

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), sharex=True, sharey=True)

for ax, (metric, title) in zip(axes, metrics):
    for group, gdf in df.groupby("broad_group", sort=False):
        color = palette[group]
        for _, mdf in gdf.groupby("model_short"):
            ax.plot(
                mdf["level"],
                mdf[metric],
                color=color,
                alpha=0.30,
                linewidth=1.1,
                marker="o",
                markersize=2.8,
                markeredgewidth=0,
            )
        mean_df = gdf.groupby("level", as_index=False)[metric].mean()
        ax.plot(
            mean_df["level"],
            mean_df[metric],
            color=color,
            alpha=0.98,
            linewidth=2.3,
            marker="o",
            markersize=4.2,
            markeredgewidth=0.5,
            markeredgecolor="white",
        )
    ax.set_title(title, pad=5)
    ax.set_xlim(-0.15, 3.15)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["L0", "L1", "L2", "L3"])
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.75)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Mean score")
for label, ax in zip(["a", "b", "c"], axes):
    ax.text(-0.04, 1.17, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top", ha="left")

handles = [
    Line2D([0], [0], color=palette[name], lw=2.3, marker="o", markersize=4, label=name)
    for name in ["Frontier general", "Other general", "Chemistry-specialized"]
]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.supxlabel("ChemPACT level", y=0.08, fontsize=8)
fig.tight_layout(rect=(0, 0.13, 1, 0.96))
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
print(OUT)
