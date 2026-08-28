from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "model_l1_l3_bubble_metrics.csv"
OUT_STEM = ROOT / "figures" / "fig1_panel_c_cross_model_scatter"

GENERAL_GROUPS = {
    "frontier_general",
    "general_reasoning",
    "general_base",
    "general_instruct",
}

GROUP_COLORS = {
    "general": "#4F7FAF",
    "chemistry": "#D77650",
}


plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9.5,
        "axes.labelsize": 10.8,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "figure.dpi": 180,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def draw_scatter(ax: plt.Axes, df: pd.DataFrame) -> None:
    # A restrained vertical gradient reinforces that lower positions indicate
    # poorer instruction following without introducing a hard threshold.
    if_gradient = np.linspace(0, 1, 256).reshape(256, 1)
    if_cmap = LinearSegmentedColormap.from_list(
        "instruction_following_background",
        [
            (0.00, "#C5E0EB"),
            (0.25, "#D3E8F0"),
            (0.50, "#E8F4F8"),
            (0.75, "#F7FBFC"),
            (1.00, "#FFFFFF"),
        ],
    )
    ax.imshow(
        if_gradient,
        extent=(-2, 102, -2, 102),
        origin="lower",
        aspect="auto",
        cmap=if_cmap,
        interpolation="bicubic",
        zorder=0,
    )

    for _, row in df.iterrows():
        is_general = row["model_group"] in GENERAL_GROUPS
        marker = "o" if is_general else "^"
        color = GROUP_COLORS["general" if is_general else "chemistry"]
        ax.scatter(
            100 * float(row["mean_CC_L1_L3"]),
            100 * float(row["mean_IF_L1_L3"]),
            s=48 if is_general else 54,
            marker=marker,
            facecolor=color,
            edgecolor="white",
            linewidth=0.75,
            alpha=0.95,
            zorder=4,
        )

    callout_color = "#A95037"
    ax.text(
        76.5,
        25,
        "Miss task\nrequirements",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="semibold",
        color=callout_color,
        linespacing=1.08,
        zorder=5,
    )

    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Chemical correctness (%)", labelpad=0.5)
    ax.set_ylabel("Instruction following (%)", labelpad=3)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    ax.set_xticks([25, 75], minor=True)
    ax.set_yticks([25, 75], minor=True)
    ax.grid(False)
    ax.tick_params(
        axis="both", which="major", length=3.0, width=0.70, color="#4A545A"
    )
    ax.tick_params(
        axis="both", which="minor", length=1.8, width=0.55, color="#7D878C"
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.spines["left"].set_color("#3F494F")
    ax.spines["bottom"].set_color("#3F494F")


def main() -> None:
    df = pd.read_csv(DATA)

    fig = plt.figure(figsize=(3.15, 3.32), facecolor="white")
    ax = fig.add_axes([0.205, 0.185, 0.735, 0.705])

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=GROUP_COLORS["general"],
            markeredgecolor="white",
            markeredgewidth=0.7,
            markersize=5.4,
            label="General model",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            linestyle="none",
            markerfacecolor=GROUP_COLORS["chemistry"],
            markeredgecolor="white",
            markeredgewidth=0.7,
            markersize=5.8,
            label="Chemistry model",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.982),
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=0.6,
        fontsize=10.0,
    )

    draw_scatter(ax, df)

    highest_joint = 100 * float(df["mean_AC_L1_L3"].max())
    fig.text(
        0.52,
        0.018,
        f"Highest joint success: {highest_joint:.1f}%",
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="semibold",
        color="#2F6C5A",
    )

    OUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT_STEM.with_suffix(".png"),
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.04,
    )
    fig.savefig(
        OUT_STEM.with_suffix(".svg"),
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.04,
    )
    fig.savefig(
        OUT_STEM.with_suffix(".pdf"),
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
