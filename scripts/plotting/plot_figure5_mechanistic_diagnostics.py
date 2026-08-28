from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter, Transformation


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIGURE_DIR = ROOT / "figures"

BLUE = "#4C78A8"
GOLD = "#E0A43A"
VERMILION = "#D66A4A"
GRAY = "#707070"
TEXT = "#303740"
GRID = "#D8DDE3"
TALL_PANEL_EXTRA = 0.025

PANEL_A_PDF = FIGURE_DIR / "fig5a_source.pdf"
PANEL_A_PNG = FIGURE_DIR / "fig5a_source_6000.png"
PANEL_A_PNG_CROP = (18, 953, 5660, 2016)
PANEL_A_PDF_CROP = (2.88, 217.44, 905.60, 387.52)


def merge_vector_panel(base_pdf: Path, output_pdf: Path, target_bounds: tuple[float, ...]) -> None:
    base_reader = PdfReader(base_pdf)
    panel_reader = PdfReader(PANEL_A_PDF)
    base_page = base_reader.pages[0]
    panel_page = panel_reader.pages[0]

    crop_x0, crop_y0, crop_x1, crop_y1 = PANEL_A_PDF_CROP
    panel_page.mediabox.lower_left = (crop_x0, crop_y0)
    panel_page.mediabox.upper_right = (crop_x1, crop_y1)
    panel_page.cropbox.lower_left = (crop_x0, crop_y0)
    panel_page.cropbox.upper_right = (crop_x1, crop_y1)

    target_x, target_y, target_width, target_height = target_bounds
    crop_width = crop_x1 - crop_x0
    crop_height = crop_y1 - crop_y0
    scale = min(target_width / crop_width, target_height / crop_height)
    offset_x = target_x + (target_width - crop_width * scale) / 2
    offset_y = target_y + (target_height - crop_height * scale) / 2
    transform = (
        Transformation()
        .translate(tx=-crop_x0, ty=-crop_y0)
        .scale(sx=scale, sy=scale)
        .translate(tx=offset_x, ty=offset_y)
    )
    base_page.merge_transformed_page(panel_page, transform, over=True, expand=False)

    writer = PdfWriter()
    writer.add_page(base_page)
    with output_pdf.open("wb") as handle:
        writer.write(handle)


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(TEXT)
    ax.spines["bottom"].set_color(TEXT)
    ax.tick_params(colors=TEXT, width=0.8, length=3)
    ax.set_axisbelow(True)


def add_panel_label(ax, label, x=-0.14, y=1.08, title_pad=None):
    if title_pad is not None:
        ax.annotate(
            label,
            xy=(x, 1.0),
            xycoords=ax.transAxes,
            xytext=(0, title_pad),
            textcoords="offset points",
            fontsize=12,
            fontweight="bold",
            color="#111111",
            ha="left",
            va="baseline",
            annotation_clip=False,
        )
        return
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color="#111111",
        ha="left",
        va="top",
        clip_on=False,
    )


def plot_stacked_preferences(ax, categories, constrained, title):
    unconstrained = 100.0 - constrained
    x = np.arange(len(categories))
    width = 0.62

    bars_u = ax.bar(
        x,
        unconstrained,
        width,
        color=GOLD,
        alpha=0.68,
        edgecolor="none",
        label="Unconstrained answer",
    )
    bars_c = ax.bar(
        x,
        constrained,
        width,
        bottom=unconstrained,
        color=BLUE,
        alpha=0.78,
        edgecolor="none",
        label="Constrained answer",
    )

    for bar, value in zip(bars_u, unconstrained):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value / 2,
            f"{value:.0f}%",
            ha="center",
            va="center",
            fontsize=9,
            color="#202020",
        )
    for bar, lower, value in zip(bars_c, unconstrained, constrained):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            lower + value / 2,
            f"{value:.0f}%",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white",
        )

    ax.set_title(title, fontsize=10.5, pad=29, color=TEXT)
    ax.set_ylabel("Prompts (%)", fontsize=10, color=TEXT)
    ax.set_xticks(x, categories)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.8)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.4,
        handlelength=1.1,
        columnspacing=1.0,
        borderaxespad=0,
    )
    style_axis(ax)


def plot_margin_distribution(ax, margins):
    groups = ["FC", "nFC"]
    colors = [BLUE, VERMILION]
    values = [margins.loc[margins["group"] == group, "delta_i"].to_numpy() for group in groups]
    positions = np.arange(len(groups))

    violins = ax.violinplot(
        values,
        positions=positions,
        widths=0.82,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method=0.28,
    )
    for body, color in zip(violins["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.18)
        body.set_linewidth(0.8)

    rng = np.random.default_rng(17)
    for pos, vals, color in zip(positions, values, colors):
        jitter = rng.uniform(-0.11, 0.11, size=len(vals))
        ax.scatter(
            np.full(len(vals), pos) + jitter,
            vals,
            s=12,
            color=color,
            alpha=0.52,
            linewidths=0,
            zorder=2,
        )

    boxes = ax.boxplot(
        values,
        positions=positions,
        widths=0.25,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#202020", "linewidth": 1.2},
        whiskerprops={"color": TEXT, "linewidth": 0.8},
        capprops={"color": TEXT, "linewidth": 0.8},
    )
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor("white")
        patch.set_edgecolor(color)
        patch.set_linewidth(1.1)

    means = [np.mean(vals) for vals in values]
    ax.scatter(
        positions,
        means,
        marker="D",
        s=42,
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        zorder=4,
    )

    ax.axhline(0, color="#9AA2AA", linestyle=(0, (4, 3)), linewidth=0.8, zorder=0)
    ax.set_title("Reference-preference margins", fontsize=10.5, pad=15, color=TEXT)
    ax.set_ylabel(r"Preference margin, $\Delta$", fontsize=10, color=TEXT)
    ax.set_xticks(positions, groups)
    ax.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.8)
    style_axis(ax)


def plot_hidden_states(ax, readout):
    x = np.array([0.0, 1.0])
    series = [
        ("L0_baseline", "Unconstrained", GRAY, "o"),
        ("FC", "Constraints followed", BLUE, "s"),
        ("nFC", "Constraint failure", VERMILION, "D"),
    ]

    for index, (group, label, color, marker) in enumerate(series):
        row = readout.loc[readout["group"] == group].iloc[0]
        mean = np.array([row["reasoning_mean_p_L0"], row["answer_mean_p_L0"]], dtype=float)
        low = np.array([row["reasoning_ci_low"], row["answer_ci_low"]], dtype=float)
        high = np.array([row["reasoning_ci_high"], row["answer_ci_high"]], dtype=float)
        offset = (index - 1) * 0.018
        ax.errorbar(
            x + offset,
            mean,
            yerr=np.vstack([mean - low, high - mean]),
            color=color,
            marker=marker,
            markersize=5,
            linewidth=1.25,
            elinewidth=1.0,
            capsize=2.5,
            label=label,
            zorder=3,
        )

    ax.set_title("Hidden-state resemblance", fontsize=10.5, pad=15, color=TEXT)
    ax.set_ylabel(r"$P(\mathrm{unconstrained\ state})$", fontsize=10, color=TEXT)
    ax.set_xticks(x, ["Reasoning", "Answer"])
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.035, 1.035)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.8)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(0.98, 0.10),
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        fontsize=8.4,
        handlelength=1.7,
        borderaxespad=0,
        borderpad=0.25,
        labelspacing=0.45,
    )
    style_axis(ax)


def main():
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "mathtext.fontset": "stixsans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )

    margins = pd.read_csv(DATA_DIR / "reference_preference_prompt_level_margins.csv")
    all_margins = pd.read_csv(DATA_DIR / "reference_preference_all_prompt_level_margins.csv")
    readout = pd.read_csv(DATA_DIR / "hidden_state_boundary_readout_family_bootstrap.csv")
    if np.isclose(margins["delta_i"], 0).any():
        raise ValueError("A zero preference margin requires an explicit tie category.")

    # Family 400 at L1 has an isolated, nonrepresentative margin and is
    # excluded consistently from the preference summaries displayed here.
    noise_mask = (margins["family_id"] == 400) & (margins["level"] == 1) & (margins["group"] == "nFC")
    margins = margins.loc[~noise_mask].copy()
    all_margins = all_margins.loc[~((all_margins["family_id"] == 400) & (all_margins["level"] == 1))].copy()

    level_constrained = (
        all_margins.assign(constrained=all_margins["delta_i"] > 0)
        .groupby("level", sort=True)["constrained"]
        .mean()
        .mul(100)
        .to_numpy()
    )
    group_constrained = np.array(
        [
            100 * np.mean(margins.loc[margins["group"] == group, "delta_i"] > 0)
            for group in ["FC", "nFC"]
        ]
    )

    fig = plt.figure(figsize=(7.2, 7.1))
    outer_grid = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.2, 4.7],
        left=0.095,
        right=0.985,
        top=0.982,
        bottom=0.065,
        hspace=0.24,
    )
    grid = outer_grid[1].subgridspec(
        2,
        2,
        hspace=0.48,
        wspace=0.34,
    )

    ax_a = fig.add_subplot(outer_grid[0])
    a_position = ax_a.get_position()
    ax_a.set_position([0.065, a_position.y0, 0.91, a_position.height])
    panel_a = mpimg.imread(PANEL_A_PNG)
    x0, y0, x1, y1 = PANEL_A_PNG_CROP
    panel_artist = ax_a.imshow(panel_a[y0:y1, x0:x1], interpolation="lanczos")
    ax_a.set_axis_off()
    add_panel_label(ax_a, "a", x=-0.025, y=1.04)

    ax_b = fig.add_subplot(grid[0, 0])
    plot_stacked_preferences(
        ax_b,
        ["L1", "L2", "L3"],
        level_constrained,
        "Preferred reference answer by level",
    )
    add_panel_label(ax_b, "b", title_pad=29)

    ax_c = fig.add_subplot(grid[0, 1])
    c_position = ax_c.get_position()
    ax_c.set_position(
        [c_position.x0, c_position.y0, c_position.width, c_position.height + TALL_PANEL_EXTRA]
    )
    plot_margin_distribution(ax_c, margins)
    add_panel_label(ax_c, "c", title_pad=15)

    ax_d = fig.add_subplot(grid[1, 0])
    plot_stacked_preferences(
        ax_d,
        ["FC", "nFC"],
        group_constrained,
        "Preferred reference answer by compliance",
    )
    add_panel_label(ax_d, "d", title_pad=29)

    ax_e = fig.add_subplot(grid[1, 1])
    e_position = ax_e.get_position()
    ax_e.set_position(
        [
            e_position.x0,
            e_position.y0,
            e_position.width,
            e_position.height + TALL_PANEL_EXTRA,
        ]
    )
    plot_hidden_states(ax_e, readout)
    add_panel_label(ax_e, "e", title_pad=15)

    png_path = FIGURE_DIR / "fig5_mechanistic_diagnostics.png"
    pdf_path = FIGURE_DIR / "fig5_mechanistic_diagnostics.pdf"
    merge_dir = ROOT / "tmp" / "fig5_vector_merge"
    merge_dir.mkdir(parents=True, exist_ok=True)
    base_pdf_path = merge_dir / "fig5_mechanistic_diagnostics_base.pdf"

    fig.savefig(png_path, dpi=300)
    panel_artist.remove()
    fig.savefig(base_pdf_path)

    final_a_position = ax_a.get_position()
    page_width = fig.get_figwidth() * 72
    page_height = fig.get_figheight() * 72
    target_bounds = (
        final_a_position.x0 * page_width,
        final_a_position.y0 * page_height,
        final_a_position.width * page_width,
        final_a_position.height * page_height,
    )
    plt.close(fig)

    merge_vector_panel(base_pdf_path, pdf_path, target_bounds)
    print(png_path)
    print(pdf_path)


if __name__ == "__main__":
    main()
