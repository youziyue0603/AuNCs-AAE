from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..style import MODEL_COLORS, SCALE_COLORS, SCALE_ORDER, apply_style, model_label
from .common import clean_spines, finalize, ordered_models, panel_label, read_csv


def _mixture_density(values: np.ndarray, grid: np.ndarray, bandwidth: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.zeros_like(grid)
    diffs = (grid[:, None] - values[None, :]) / bandwidth
    density = np.exp(-0.5 * diffs * diffs).sum(axis=1)
    max_density = density.max()
    return density / max_density if max_density > 0 else density


def reproduce_fig5() -> str:
    """Reproduce the revised augmentation-scale figure with model-consistent colours."""

    apply_style()
    df = read_csv("fig5_scale_model.csv")
    models = ordered_models(df["model"].unique())
    x_positions = np.arange(len(SCALE_ORDER))
    vir_to_pos = {scale: i for i, scale in enumerate(SCALE_ORDER)}

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.4, 2.75),
        gridspec_kw={"width_ratios": [1.05, 1.25, 1.10], "wspace": 0.48},
    )

    ax = axes[0]
    for model in models:
        sub = df[df["model"] == model].set_index("scale").loc[SCALE_ORDER]
        color = MODEL_COLORS.get(model, "#555555")
        ax.plot(
            x_positions,
            sub["F1"],
            marker="o",
            markersize=3.2,
            linewidth=1.35,
            color=color,
            label=model_label(model),
        )
        ax.fill_between(
            x_positions,
            sub["F1"] - sub["F1_SD"],
            sub["F1"] + sub["F1_SD"],
            color=color,
            alpha=0.09,
            linewidth=0,
        )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(SCALE_ORDER)
    ax.set_xlabel("Augmentation scale")
    ax.set_ylabel("CV F1")
    ax.set_title("Scale response as model-wise curves")
    ax.grid(color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(a)")

    ax = axes[1]
    f1_grid = np.linspace(0.55, 1.02, 350)
    y_positions = np.arange(len(models))
    for y_idx, model in enumerate(models):
        for scale in SCALE_ORDER:
            sub = df[(df["model"] == model) & (df["scale"] == scale)]
            if sub.empty:
                continue
            mean = float(sub["F1"].iloc[0])
            sd = max(float(sub["F1_SD"].iloc[0]), 0.018)
            density = np.exp(-0.5 * ((f1_grid - mean) / sd) ** 2)
            density = density / density.max() * 0.22
            color = SCALE_COLORS[scale]
            ax.fill_between(
                f1_grid,
                y_idx - density,
                y_idx + density,
                color=color,
                alpha=0.36 if scale != "50k" else 0.48,
                linewidth=0.25,
                edgecolor=color,
            )
            ax.plot([mean, mean], [y_idx - 0.18, y_idx + 0.18], color=color, linewidth=0.55, alpha=0.7)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([model_label(m) for m in models])
    ax.set_xlabel("CV F1 (mean ± SD shown as density width)")
    ax.set_ylabel("Model")
    ax.set_title("Model-wise ridgeline summaries")
    ax.grid(axis="x", color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(b)")

    ax = axes[2]
    gap_grid = np.linspace(-0.035, 0.035, 350)
    y_positions = np.arange(len(SCALE_ORDER))
    for y_idx, scale in enumerate(SCALE_ORDER):
        sub = df[df["scale"] == scale]
        density = _mixture_density(sub["generalization_gap"].to_numpy(), gap_grid, bandwidth=0.006)
        width = density * 0.33
        fill_color = SCALE_COLORS[scale]
        ax.fill_between(
            gap_grid,
            y_idx - width,
            y_idx + width,
            color=fill_color,
            alpha=0.42,
            edgecolor=fill_color,
            linewidth=0.7,
        )
        for _, row in sub.iterrows():
            ax.scatter(
                row["generalization_gap"],
                y_idx,
                s=14,
                color=MODEL_COLORS.get(row["model"], "#555555"),
                edgecolor="white",
                linewidth=0.4,
                zorder=4,
            )
    ax.set_yticks(y_positions)
    ax.set_yticklabels(SCALE_ORDER)
    ax.set_xlabel("Generalization gap: Test F1 - CV F1 mean")
    ax.set_ylabel("Augmentation scale")
    ax.set_title("Held-out gap distributions")
    ax.set_xlim(-0.035, 0.035)
    ax.grid(axis="x", color="#EFEFEF", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(c)")

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=MODEL_COLORS[m], label=model_label(m), markersize=4)
        for m in models
    ]
    axes[2].legend(handles=handles, frameon=False, bbox_to_anchor=(1.02, 0.5), loc="center left", borderaxespad=0)
    fig.subplots_adjust(left=0.07, right=0.82, bottom=0.20, top=0.84, wspace=0.50)
    return str(finalize(fig, "fig5_reproduced.pdf"))
