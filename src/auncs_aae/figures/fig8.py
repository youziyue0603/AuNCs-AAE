from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..style import PROTOCOL_COLORS, apply_style
from .common import clean_spines, finalize, panel_label, read_csv


def reproduce_fig8() -> str:
    """Reproduce grouped generalisation, calibration, and sensitivity diagnostics."""

    apply_style()
    group = read_csv("group_generalization.csv")
    calibration = read_csv("calibration.csv")
    sensitivity = read_csv("parameter_sensitivity.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.1))

    ax = axes[0, 0]
    protocols = list(group["protocol"].drop_duplicates())
    x = np.arange(len(protocols))
    width = 0.36
    for i, aug in enumerate(["No augmentation", "AAE"]):
        sub = group[group["augmentation"] == aug].set_index("protocol").loc[protocols]
        ax.bar(
            x + (i - 0.5) * width,
            sub["MCC"],
            width=width,
            color=PROTOCOL_COLORS.get(aug, "#777777"),
            label=aug,
            linewidth=0,
            alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["LO ligand", "LO publication", "LO region"], rotation=25, ha="right")
    ax.set_ylabel("MCC")
    ax.set_title("Grouped generalisation checks")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(a)")

    ax = axes[0, 1]
    summary = calibration[calibration["row_type"] == "summary"]
    sub = summary[(summary["model"] == "MLP") & (summary["vir_num"].isin([0, 2000, 5000, 20000, 50000]))]
    ax.plot(sub["vir_num"], sub["Brier"], marker="o", color="#4C78A8", label="Brier", linewidth=1.3)
    ax.plot(sub["vir_num"], sub["ECE"], marker="s", color="#F58518", label="ECE", linewidth=1.3)
    ax.set_xscale("symlog", linthresh=2000)
    ax.set_xticks([0, 2000, 5000, 20000, 50000])
    ax.set_xticklabels(["0", "2k", "5k", "20k", "50k"])
    ax.set_ylabel("Calibration error")
    ax.set_xlabel("Virtual samples")
    ax.set_title("MLP calibration across scale")
    ax.legend(frameon=False)
    ax.grid(color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(b)")

    ax = axes[1, 0]
    curves = calibration[(calibration["row_type"] == "curve") & (calibration["model"] == "MLP")]
    for method, color in [("uncalibrated", "#777777"), ("Platt", "#4C78A8"), ("isotonic", "#F58518")]:
        sub = curves[curves["calibration"] == method]
        ax.plot(
            sub["mean_predicted_probability"],
            sub["observed_fraction"],
            marker="o",
            linewidth=1.3,
            color=color,
            label=method,
        )
    ax.plot([0, 1], [0, 1], color="#BBBBBB", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction")
    ax.set_title("Reliability curves at 20k")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.grid(color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(c)")

    ax = axes[1, 1]
    grid = sensitivity[sensitivity["scenario_type"] == "parameter_grid"]
    grid = grid[grid["affi"] == 0.98]
    pivot = grid.pivot(index="beta", columns="alpha", values="MCC").sort_index(ascending=False)
    image = ax.imshow(pivot.to_numpy(), cmap="YlOrRd", vmin=0.70, vmax=0.77, aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([f"{v:g}" for v in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([f"{v:g}" for v in pivot.index])
    ax.set_xlabel("alpha")
    ax.set_ylabel("beta")
    ax.set_title("AAE parameter sensitivity (MCC)")
    for i, beta in enumerate(pivot.index):
        for j, alpha in enumerate(pivot.columns):
            ax.text(j, i, f"{pivot.loc[beta, alpha]:.3f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    panel_label(ax, "(d)")

    fig.tight_layout()
    return str(finalize(fig, "fig8_reproduced.pdf"))
