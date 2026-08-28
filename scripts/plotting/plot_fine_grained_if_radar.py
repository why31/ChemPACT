from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from model_plot_styles import MODEL_COLORS, SELECTED_MODEL_MARKERS


ROOT = Path(__file__).resolve().parents[1]
FINE_GRAINED = ROOT / "data" / "fine_grained_if_metrics_updated.csv"
LEVEL_METRICS = ROOT / "data" / "model_level_metrics_updated.csv"
OUT_PNG = ROOT / "figures" / "fig4_fine_grained_if_radar.png"
OUT_SVG = ROOT / "figures" / "fig4_fine_grained_if_radar.svg"


MODEL_STYLES = {
    "GPT-5.4": {"label": "GPT-5.4", "color": MODEL_COLORS["GPT-5.4"], "marker": SELECTED_MODEL_MARKERS["GPT-5.4"]},
    "Qwen3.5-35B-A3B": {"label": "Qwen3.5-35B", "color": MODEL_COLORS["Qwen3.5-35B-A3B"], "marker": SELECTED_MODEL_MARKERS["Qwen3.5-35B-A3B"]},
    "Qwen2.5-Instruct": {"label": "Qwen2.5-Inst.", "color": MODEL_COLORS["Qwen2.5-Instruct"], "marker": SELECTED_MODEL_MARKERS["Qwen2.5-Instruct"]},
    "ChemDFM-v2": {"label": "ChemDFM-v2", "color": MODEL_COLORS["ChemDFM-v2"], "marker": SELECTED_MODEL_MARKERS["ChemDFM-v2"]},
    "ChemDFM-R": {"label": "ChemDFM-R", "color": MODEL_COLORS["ChemDFM-R"], "marker": SELECTED_MODEL_MARKERS["ChemDFM-R"]},
    "Chem-R": {"label": "Chem-R", "color": MODEL_COLORS["Chem-R"], "marker": SELECTED_MODEL_MARKERS["Chem-R"]},
}

LEVEL_AXES = {
    1: [("IF", "Overall IF"), ("fc", "Output form"), ("sc", "Chemical\nrepresentation")],
    2: [
        ("IF", "Overall IF"),
        ("fc", "Output form"),
        ("sc", "Chemical\nrepresentation"),
        ("pc", "Required\ncontent"),
        ("nc", "Forbidden\ncontent"),
    ],
    3: [
        ("IF", "Overall IF"),
        ("fc", "Output form"),
        ("sc", "Chemical\nrepresentation"),
        ("pc", "Required\ncontent"),
        ("nc", "Forbidden\ncontent"),
        ("lc", "Conditional\nlogic"),
    ],
}


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.7,
        "axes.titlesize": 10.5,
        "legend.fontsize": 7.5,
        "figure.dpi": 150,
        "savefig.dpi": 450,
        "svg.fonttype": "none",
    }
)


def values_for_level(
    fine_grained: pd.DataFrame,
    metrics: pd.DataFrame,
    model: str,
    level: int,
) -> list[float]:
    fine = fine_grained.loc[
        (fine_grained["model"] == model) & (fine_grained["level"] == level)
    ].iloc[0]
    overall = metrics.loc[
        (metrics["model"] == model) & (metrics["level"] == level), "IF"
    ].iloc[0]
    lookup = {"IF": overall, **fine.to_dict()}
    return [float(lookup[key]) for key, _ in LEVEL_AXES[level]]


def configure_axis(ax: plt.Axes, level: int) -> None:
    labels = [label for _, label in LEVEL_AXES[level]]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles)
    ax.set_xticklabels([])
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels([])
    ax.grid(color="#D9DEE5", linewidth=0.65)
    ax.spines["polar"].set_color("#495057")
    ax.spines["polar"].set_linewidth(0.7)
    ax.set_title(f"L{level}", pad=16, fontweight="bold")

    for angle, label in zip(angles, labels):
        x_direction = np.sin(angle)
        y_direction = np.cos(angle)
        if abs(x_direction) < 0.15:
            horizontal_alignment = "center"
        else:
            horizontal_alignment = "left" if x_direction > 0 else "right"

        if y_direction > 0.65:
            vertical_alignment = "bottom"
        elif y_direction < -0.65:
            vertical_alignment = "top"
        else:
            vertical_alignment = "center"

        ax.text(
            angle,
            1.045 if label == "Overall IF" else 1.08,
            label,
            fontsize=8.0,
            ha=horizontal_alignment,
            va=vertical_alignment,
            linespacing=0.95,
            clip_on=False,
        )


def main() -> None:
    fine_grained = pd.read_csv(FINE_GRAINED)
    metrics = pd.read_csv(LEVEL_METRICS)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(8.9, 2.95),
        subplot_kw={"projection": "polar"},
    )
    for level, ax in zip((1, 2, 3), axes):
        configure_axis(ax, level)
        angles = np.linspace(0, 2 * np.pi, len(LEVEL_AXES[level]), endpoint=False)
        closed_angles = np.append(angles, angles[0])
        for model, style in MODEL_STYLES.items():
            values = values_for_level(fine_grained, metrics, model, level)
            closed_values = np.append(values, values[0])
            ax.plot(
                closed_angles,
                closed_values,
                color=style["color"],
                linewidth=1.5,
                marker=style["marker"],
                markersize=3.2,
                markeredgecolor="white",
                markeredgewidth=0.35,
            )
    handles = [
        Line2D(
            [0],
            [0],
            color=style["color"],
            marker=style["marker"],
            linewidth=1.5,
            markersize=4,
            markeredgecolor="white",
            markeredgewidth=0.35,
            label=style["label"],
        )
        for style in MODEL_STYLES.values()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        handlelength=1.9,
        columnspacing=0.8,
        bbox_to_anchor=(0.5, 0.090),
    )
    fig.tight_layout(rect=(0.01, 0.075, 0.99, 0.985), w_pad=1.0)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, bbox_inches="tight", facecolor="white", pad_inches=0.05)
    fig.savefig(OUT_SVG, bbox_inches="tight", facecolor="white", pad_inches=0.05)


if __name__ == "__main__":
    main()
