from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_FILE = ROOT / "data" / "fine_grained_if_metrics_updated.csv"
FIGURE_DIR = ROOT / "figures"
FIGURE_STEM = "fig3_fine_grained_if_heatmap"

# Level--constraint combinations with limited applicability are omitted from
# the main figure; Supplementary Table S1 reports all applicability counts.
LEVEL_COLUMNS = {
    1: ["fc", "sc"],
    2: ["fc", "sc", "pc", "nc"],
    3: ["fc", "sc", "pc", "nc", "lc"],
}

COLUMN_LABELS = {
    "fc": "output\nform",
    "sc": "chemical\nrepresentation",
    "pc": "required\ncontent",
    "nc": "forbidden\ncontent",
    "lc": "conditional\nlogic",
}

# Keep the display names used in the manuscript figure while retaining the
# full model identifiers in the source data.
MODEL_LABELS = {
    "GPT-5.4": "GPT-5.4",
    "Gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "Claude-sonnet-4.6": "Claude 4.6",
    "Qwen3.5-35B-A3B": "Qwen3.5 35B-A3B",
    "Qwen3.5-9B": "Qwen3.5 9B",
    "Qwen3.5-9B-Base": "Qwen3.5 Base",
    "Qwen2.5-Instruct": "Qwen2.5 Inst.",
    "ChemDFM-v2": "ChemDFM-v2",
    "ChemDFM-R": "ChemDFM-R",
    "Chem-R": "Chem-R",
    "LlaSMol-Mistral-7B": "LlaSMol-7B",
    "ChemLLM": "ChemLLM",
}

BLUE_CMAP = matplotlib.colormaps["Blues"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 10,
        "figure.dpi": 160,
        "savefig.dpi": 320,
        "svg.fonttype": "none",
    }
)


def load_data() -> tuple[pd.DataFrame, list[str]]:
    data = pd.read_csv(DATA_FILE)
    required_columns = {"model", "level", *COLUMN_LABELS}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns in {DATA_FILE}: {missing}")

    model_order = data.loc[data["level"].eq(1), "model"].tolist()
    unknown_models = [model for model in model_order if model not in MODEL_LABELS]
    if unknown_models:
        unknown = ", ".join(unknown_models)
        raise ValueError(f"Missing display labels for models: {unknown}")
    return data, model_order


def level_matrix(
    data: pd.DataFrame, model_order: list[str], level: int
) -> np.ndarray:
    level_data = data.loc[data["level"].eq(level)].set_index("model")
    missing_models = [model for model in model_order if model not in level_data.index]
    if missing_models:
        missing = ", ".join(missing_models)
        raise ValueError(f"Missing L{level} data for models: {missing}")
    return level_data.loc[model_order, LEVEL_COLUMNS[level]].to_numpy(dtype=float)


def annotate_cells(ax: plt.Axes, values: np.ndarray) -> None:
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            if np.isnan(value):
                label = "--"
                color = "#888888"
            else:
                label = f"{value:.2f}"
                color = "white" if value > 0.62 else "#222222"
            ax.text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                fontsize=7.4,
                color=color,
            )


def main() -> None:
    data, model_order = load_data()
    row_labels = [MODEL_LABELS[model] for model in model_order]

    fig = plt.figure(figsize=(11.6, 7.7))
    grid = fig.add_gridspec(
        1,
        4,
        width_ratios=[2.6, 4.0, 4.8, 0.18],
        left=0.12,
        right=0.94,
        bottom=0.16,
        top=0.92,
        wspace=0.28,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    colorbar_axis = fig.add_subplot(grid[0, 3])

    image = None
    for panel_index, (ax, level) in enumerate(zip(axes, (1, 2, 3))):
        columns = LEVEL_COLUMNS[level]
        values = level_matrix(data, model_order, level)
        image = ax.imshow(
            values,
            aspect="auto",
            interpolation="none",
            vmin=0,
            vmax=1,
            cmap=BLUE_CMAP,
        )

        ax.set_title(f"L{level}", pad=9)
        ax.text(
            -0.18,
            1.035,
            chr(ord("a") + panel_index),
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=13,
            fontweight="bold",
        )
        ax.set_xticks(
            np.arange(len(columns)),
            [COLUMN_LABELS[column] for column in columns],
            rotation=35,
            ha="right",
            rotation_mode="anchor",
        )
        ax.set_yticks(np.arange(len(row_labels)))
        if panel_index == 0:
            ax.set_yticklabels(row_labels)
        else:
            ax.set_yticklabels([])

        ax.tick_params(axis="x", length=4, width=0.8, pad=5)
        ax.tick_params(axis="y", length=4, width=0.8)
        ax.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.grid(which="minor", color="white", linewidth=1.0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        annotate_cells(ax, values)

    if image is None:
        raise RuntimeError("No heat-map panels were generated")

    colorbar = fig.colorbar(image, cax=colorbar_axis, ticks=np.linspace(0, 1, 6))
    colorbar.set_label("Fine-grained IF score", labelpad=10)
    colorbar.ax.tick_params(length=4, width=0.8)

    FIGURE_DIR.mkdir(exist_ok=True)
    fig.savefig(
        FIGURE_DIR / f"{FIGURE_STEM}.png",
        dpi=320,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.08,
    )
    fig.savefig(
        FIGURE_DIR / f"{FIGURE_STEM}.svg",
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.08,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
