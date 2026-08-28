from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "steering_final_robust_metrics.csv"
OUT_PNG = ROOT / "figures" / "figS1_activation_steering.png"
OUT_SVG = ROOT / "figures" / "figS1_activation_steering.svg"


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.8,
        "figure.dpi": 150,
        "savefig.dpi": 500,
    }
)


def value(df, experiment, task, condition, metric):
    match = df[
        (df["experiment"] == experiment)
        & (df["task"] == task)
        & (df["condition"] == condition)
    ]
    if len(match) != 1:
        raise ValueError(
            f"Expected one row for {experiment}/{task}/{condition}; found {len(match)}"
        )
    return float(match.iloc[0][metric])


def annotate_heatmap(ax, matrix):
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            score = matrix[row, col]
            color = "white" if score >= 0.55 else "#24323A"
            ax.text(
                col,
                row,
                f"{score:.2f}",
                ha="center",
                va="center",
                color=color,
                fontsize=8.0,
            )


df = pd.read_csv(DATA)

panel_a_rows = [
    (
        "IUPAC to SMILES\nTarget",
        "exp1_key_only",
        "iupac_to_smiles",
        "key_instruction_unsteered",
        "no_instruction_steered_no_to_key",
    ),
    (
        "IUPAC to SMILES\nTarget + formula",
        "exp2_formula_no_to_instruction",
        "iupac_to_smiles",
        "verbose_formula_unsteered",
        "no_instruction_steered_no_to_verbose_formula",
    ),
    (
        "SMILES to IUPAC\nTarget",
        "exp1_key_only",
        "smiles_to_iupac",
        "key_instruction_unsteered",
        "no_instruction_steered_no_to_key",
    ),
    (
        "SMILES to IUPAC\nTarget + formula",
        "exp2_formula_no_to_instruction",
        "smiles_to_iupac",
        "verbose_formula_unsteered",
        "no_instruction_steered_no_to_verbose_formula",
    ),
]
panel_a = np.array(
    [
        [
            value(df, experiment, task, target_condition, "strict_json_follow"),
            value(df, experiment, task, steered_condition, "strict_json_follow"),
        ]
        for _, experiment, task, target_condition, steered_condition in panel_a_rows
    ]
)

panel_b_rows = []
panel_b_labels = []
for task, task_label in [
    ("iupac_to_smiles", "IUPAC to SMILES"),
    ("smiles_to_iupac", "SMILES to IUPAC"),
]:
    for condition, condition_label in [
        ("low_unsteered", "Lower prompt"),
        ("high_unsteered", "Higher prompt"),
        ("low_steered_to_high", "Lower + steering"),
    ]:
        panel_b_rows.append(
            [
                value(
                    df,
                    "exp3_low_to_high",
                    task,
                    condition,
                    "strict_json_follow",
                ),
                value(
                    df,
                    "exp3_low_to_high",
                    task,
                    condition,
                    "molecule_end_to_end_accuracy",
                ),
                value(
                    df,
                    "exp3_low_to_high",
                    task,
                    condition,
                    "joint_explicit_accuracy",
                ),
            ]
        )
        panel_b_labels.append(f"{task_label}\n{condition_label}")
panel_b = np.array(panel_b_rows)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(7.35, 3.15),
    gridspec_kw={"width_ratios": [0.88, 1.12]},
)

cmap = plt.get_cmap("Blues")
image_a = axes[0].imshow(panel_a, vmin=0, vmax=1, cmap=cmap, aspect="auto")
axes[0].set_title("From unconstrained prompts", pad=7)
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(
    ["Constrained\n(unsteered)", "Unconstrained\n+ steering"]
)
axes[0].set_yticks(range(len(panel_a_rows)))
axes[0].set_yticklabels([row[0] for row in panel_a_rows])
annotate_heatmap(axes[0], panel_a)

axes[1].imshow(panel_b, vmin=0, vmax=1, cmap=cmap, aspect="auto")
axes[1].set_title("Low-to-high compliance", pad=7)
axes[1].set_xticks([0, 1, 2])
axes[1].set_xticklabels(
    ["Strict JSON\ncompliance", "Molecule\naccuracy", "Joint\nsuccess"]
)
axes[1].set_yticks(range(len(panel_b_labels)))
axes[1].set_yticklabels(panel_b_labels)
annotate_heatmap(axes[1], panel_b)

for label, ax in zip(["a", "b"], axes):
    ax.text(
        -0.18,
        1.12,
        label,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="top",
        ha="left",
    )
    for spine in ax.spines.values():
        spine.set_color("#AAB3B8")
        spine.set_linewidth(0.6)
    ax.set_xticks(np.arange(-0.5, ax.images[0].get_array().shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, ax.images[0].get_array().shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.1)
    ax.tick_params(which="minor", bottom=False, left=False)

cbar_ax = fig.add_axes([0.935, 0.18, 0.014, 0.66])
cbar = fig.colorbar(image_a, cax=cbar_ax)
cbar.set_label("Rate", rotation=90, labelpad=7)
cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])

fig.subplots_adjust(left=0.18, right=0.91, bottom=0.18, top=0.86, wspace=0.66)
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PNG, bbox_inches="tight")
fig.savefig(OUT_SVG, bbox_inches="tight")
print(OUT_PNG)
print(OUT_SVG)
