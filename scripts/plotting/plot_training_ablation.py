from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "training_ablation_metrics.csv"
OUT_PNG = ROOT / "figures" / "fig6_training_ablation.png"
OUT_SVG = ROOT / "figures" / "fig6_training_ablation.svg"


SETTINGS = [
    "answer_changing_plus_general",
    "answer_invariant_plus_general",
    "answer_invariant_no_general",
]
LEGEND_LABELS = {
    "answer_changing_plus_general": "Answer-changing + general",
    "answer_invariant_plus_general": "Answer-invariant + general",
    "answer_invariant_no_general": "Answer-invariant only",
}
HEATMAP_LABELS = {
    "answer_changing_plus_general": "Answer-changing\n+ general",
    "answer_invariant_plus_general": "Answer-invariant\n+ general",
    "answer_invariant_no_general": "Answer-invariant\nonly",
}
COLORS = {
    "answer_changing_plus_general": "#4C78A8",
    "answer_invariant_plus_general": "#A75D78",
    "answer_invariant_no_general": "#7C7C7C",
}
MARKERS = {
    "answer_changing_plus_general": "o",
    "answer_invariant_plus_general": "s",
    "answer_invariant_no_general": "^",
}
LINESTYLES = {
    "answer_changing_plus_general": "-",
    "answer_invariant_plus_general": "-",
    "answer_invariant_no_general": "--",
}


plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "figure.dpi": 160,
        "savefig.dpi": 450,
        "svg.fonttype": "none",
    }
)


def main() -> None:
    data = pd.read_csv(DATA)
    fig = plt.figure(figsize=(7.2, 2.9))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.28, 1], wspace=0.43)
    line_ax = fig.add_subplot(grid[0, 0])
    heat_ax = fig.add_subplot(grid[0, 1])

    for setting in SETTINGS:
        subset = data.loc[data["setting"] == setting].sort_values("level")
        line_ax.plot(
            subset["level"],
            subset["IF"],
            color=COLORS[setting],
            marker=MARKERS[setting],
            linestyle=LINESTYLES[setting],
            markersize=4.2,
            linewidth=1.9,
            label=LEGEND_LABELS[setting],
        )
    line_ax.set_xlim(-0.15, 3.15)
    line_ax.set_ylim(0, 1.02)
    line_ax.set_xticks([0, 1, 2, 3], ["L0", "L1", "L2", "L3"])
    line_ax.set_ylabel("Instruction following (IF)")
    line_ax.set_title("IF across levels", pad=6)
    line_ax.grid(axis="y", color="#D9DEE2", linewidth=0.6)
    line_ax.spines["top"].set_visible(False)
    line_ax.spines["right"].set_visible(False)
    line_ax.legend(
        frameon=False,
        loc="lower right",
        handlelength=2.1,
        labelspacing=0.35,
    )

    level_one = data.loc[data["level"] == 1].set_index("setting")
    matrix = level_one.loc[SETTINGS, ["IF", "CC", "AC"]].to_numpy(dtype=float)
    image = heat_ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    heat_ax.set_xticks([0, 1, 2], ["IF", "CC", "JS"])
    heat_ax.set_yticks(
        np.arange(len(SETTINGS)),
        [HEATMAP_LABELS[s] for s in SETTINGS],
    )
    heat_ax.tick_params(axis="y", labelsize=7.5, pad=4)
    for label in heat_ax.get_yticklabels():
        label.set_linespacing(0.95)
    heat_ax.set_title("L1 scores", pad=6)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            heat_ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > 0.62 else "#222222",
            )
    heat_ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    heat_ax.set_yticks(np.arange(-0.5, len(SETTINGS), 1), minor=True)
    heat_ax.grid(which="minor", color="white", linewidth=1.1)
    heat_ax.tick_params(which="minor", bottom=False, left=False)
    for spine in heat_ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=heat_ax, fraction=0.04, pad=0.035)
    colorbar.set_ticks([0.0, 0.5, 1.0])
    colorbar.set_label("Score", rotation=90, labelpad=7)
    colorbar.ax.tick_params(labelsize=7.5)

    for label, ax in zip(("a", "b"), (line_ax, heat_ax)):
        ax.text(
            -0.13,
            1.09,
            label,
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            va="top",
        )

    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.17, top=0.88)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, bbox_inches="tight", facecolor="white", pad_inches=0.05)
    fig.savefig(OUT_SVG, bbox_inches="tight", facecolor="white", pad_inches=0.05)


if __name__ == "__main__":
    main()
