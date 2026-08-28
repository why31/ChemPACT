from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from model_plot_styles import MODEL_COLORS


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "model_l1_l3_bubble_metrics.csv"
OUT_PNG = ROOT / "figures" / "fig2a_bubble_main_revised_legend_key_soft.png"
OUT_SVG = ROOT / "figures" / "fig2a_bubble_main_revised_legend_key_soft.svg"

X_LIM = (-0.02, 1.02)
Y_LIM = (-0.03, 1.02)


LABEL_POSITIONS = {
    "GPT-5.4": (0.995, 0.845, "right"),
    "Gemini-3.1-pro-preview": (0.790, 1.000, "right"),
    "Claude-sonnet-4.6": (0.668, 0.570, "left"),
    "Qwen3.5-35B-A3B": (0.550, 0.875, "right"),
    "Qwen3.5-9B": (0.520, 0.675, "right"),
    "Qwen3.5-9B-Base": (0.278, 0.665, "right"),
    "Qwen2.5-Instruct": (0.263, 0.560, "left"),
    "ChemDFM-v2": (0.397, 0.515, "left"),
    "ChemDFM-R": (0.468, 0.200, "left"),
    "Chem-R": (0.405, 0.035, "left"),
    "LlaSMol-Mistral-7B": (0.155, 0.108, "left"),
    "ChemLLM": (0.060, 0.032, "left"),
}

LEADER_MODELS = {
    "GPT-5.4",
    "Gemini-3.1-pro-preview",
    "Qwen3.5-35B-A3B",
    "Qwen3.5-9B",
}


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 160,
        "savefig.dpi": 450,
        "svg.fonttype": "none",
    }
)


def add_qualitative_regions(ax: plt.Axes) -> None:
    # Bilinear blending keeps the four patterns qualitative rather than
    # implying benchmark-defined cutoffs at CC=0.5 or IF=0.5.
    x = np.linspace(0.0, 1.0, 500)
    y = np.linspace(0.0, 1.0, 500)
    x_weight = (0.5 * (1 + np.tanh((x - 0.5) / 0.20)))[None, :, None]
    y_weight = (0.5 * (1 + np.tanh((y - 0.5) / 0.20)))[:, None, None]
    bottom_left = np.asarray(to_rgb("#F8F9FA"))
    bottom_right = np.asarray(to_rgb("#FFD0CC"))
    top_left = np.asarray(to_rgb("#CCF4FF"))
    top_right = np.asarray(to_rgb("#E1FADD"))
    background = (
        (1 - x_weight) * (1 - y_weight) * bottom_left
        + x_weight * (1 - y_weight) * bottom_right
        + (1 - x_weight) * y_weight * top_left
        + x_weight * y_weight * top_right
    )
    ax.imshow(
        background,
        extent=[X_LIM[0], X_LIM[1], Y_LIM[0], Y_LIM[1]],
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        alpha=0.90,
        zorder=0,
    )

    regions = [
        (0.25, 0.78, "Instruction\nonly"),
        (0.75, 0.78, "Joint\nsuccess"),
        (0.25, 0.24, "Joint\nfailure"),
        (0.77, 0.24, "Chemistry\nonly"),
    ]
    for x, y, label in regions:
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=12.0,
            color="#78858B",
            fontweight="bold",
            alpha=0.80,
            zorder=1,
        )


def short_label(row: pd.Series) -> str:
    labels = {
        "Gemini-3.1-pro-preview": "Gemini 3.1 Pro",
        "Claude-sonnet-4.6": "Claude 4.6",
        "Qwen3.5-35B-A3B": "Qwen3.5-35B",
        "Qwen3.5-9B": "Qwen3.5-9B",
        "Qwen3.5-9B-Base": "Qwen3.5 Base",
        "Qwen2.5-Instruct": "Qwen2.5 Inst.",
        "LlaSMol-Mistral-7B": "LlaSMol-7B",
    }
    return labels.get(row["model"], row["model_short"])


def add_size_legend(ax: plt.Axes) -> None:
    ax.add_patch(
        Rectangle(
            (0.855, 0.062),
            0.140,
            0.403,
            transform=ax.transAxes,
            facecolor=(1.0, 1.0, 1.0, 0.52),
            edgecolor="none",
            linewidth=0,
            clip_on=False,
            zorder=4,
        )
    )
    ax.text(
        0.925,
        0.445,
        "Bubble area",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="semibold",
        color="#303438",
        zorder=5,
    )
    ax.text(
        0.925,
        0.411,
        "Mean joint\nsuccess",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.1,
        color="#596267",
        linespacing=1.05,
        zorder=5,
    )
    for y, value in zip([0.340, 0.265, 0.175], [0.1, 0.4, 0.7]):
        ax.scatter(
            0.925,
            y,
            s=70 + 3800 * value,
            transform=ax.transAxes,
            facecolor=(0.69, 0.72, 0.74, 0.48),
            edgecolor="#667178",
            linewidth=0.75,
            clip_on=False,
            zorder=5,
        )
        ax.text(
            0.925,
            y,
            f"{value:.1f}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=6.4,
            color="#202428",
            zorder=6,
        )


def main() -> None:
    df = pd.read_csv(DATA)
    fig, ax = plt.subplots(figsize=(7.15, 5.25))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.985, bottom=0.135)
    add_qualitative_regions(ax)

    ax.set_xlim(*X_LIM)
    ax.set_ylim(*Y_LIM)

    for _, row in df.iterrows():
        color = MODEL_COLORS[row["model"]]
        size = 70 + 3800 * float(row["mean_AC_L1_L3"])
        ax.scatter(
            row["mean_CC_L1_L3"],
            row["mean_IF_L1_L3"],
            s=size,
            color=color,
            alpha=0.84,
            edgecolor="white",
            linewidth=1.2,
            zorder=3,
        )

    for _, row in df.iterrows():
        label_x, label_y, horizontal_alignment = LABEL_POSITIONS[row["model"]]
        common_text = {
            "fontsize": 7.35,
            "color": "#232323",
            "ha": horizontal_alignment,
            "va": "center",
            "zorder": 4,
        }
        if row["model"] in LEADER_MODELS:
            ax.annotate(
                short_label(row),
                xy=(row["mean_CC_L1_L3"], row["mean_IF_L1_L3"]),
                xytext=(label_x, label_y),
                arrowprops={
                    "arrowstyle": "-",
                    "lw": 0.65,
                    "color": "#5F666A",
                    "shrinkA": 3,
                    "shrinkB": 0,
                },
                **common_text,
            )
        else:
            ax.text(
                label_x,
                label_y,
                short_label(row),
                **common_text,
            )

    add_size_legend(ax)

    ax.set_xlabel("Mean chemical correctness")
    ax.set_ylabel("Mean instruction following")
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(False)
    ax.tick_params(axis="both", length=3.5, width=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, bbox_inches="tight", facecolor="white", pad_inches=0.06)
    fig.savefig(OUT_SVG, bbox_inches="tight", facecolor="white", pad_inches=0.06)


if __name__ == "__main__":
    main()
