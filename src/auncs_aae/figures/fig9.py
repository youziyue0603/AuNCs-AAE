from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..style import apply_style
from .common import clean_spines, finalize, panel_label, read_csv


def reproduce_fig9() -> str:
    """Reproduce stability, explainability, symbolic-regression, and external-audit panels."""

    apply_style()
    tree = read_csv("tree_stability.csv")
    shap = read_csv("shap_importance.csv")
    symbolic = read_csv("symbolic_regression.csv")
    external = read_csv("external_validation_audit.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))

    ax = axes[0, 0]
    tree_sorted = tree.sort_values("split_frequency")
    ax.barh(tree_sorted["feature"], tree_sorted["split_frequency"], color="#4C78A8", linewidth=0)
    ax.set_xlabel("Split frequency")
    ax.set_title("Decision-tree stability")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(a)")

    ax = axes[0, 1]
    shap_sorted = shap.sort_values("mean_abs_SHAP")
    ax.barh(shap_sorted["feature"], shap_sorted["mean_abs_SHAP"], color="#F58518", linewidth=0)
    ax.set_xlabel("Mean |SHAP|")
    ax.set_title("Held-out SHAP importance")
    ax.grid(axis="x", color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(b)")

    ax = axes[1, 0]
    x = np.arange(len(symbolic))
    width = 0.24
    for i, metric in enumerate(["ACC", "F1", "MCC"]):
        ax.bar(x + (i - 1) * width, symbolic[metric], width=width, label=metric, linewidth=0)
    ax.set_xticks(x)
    ax.set_xticklabels(symbolic["model"], rotation=25, ha="right")
    ax.set_ylim(0.45, 0.80)
    ax.set_ylabel("Score")
    ax.set_title("Symbolic-regression baseline")
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis="y", color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(c)")

    ax = axes[1, 1]
    colors = external["predicted_label"].map({0: "#4C78A8", 1: "#F58518"}).fillna("#777777")
    ax.scatter(
        external["sample"],
        external["predicted_probability"],
        c=colors,
        s=38,
        edgecolors="white",
        linewidth=0.6,
        zorder=3,
    )
    for _, row in external.iterrows():
        marker = "OK" if int(row["observed_label"]) == int(row["predicted_label"]) else "ERR"
        ax.text(row["sample"], row["predicted_probability"] + 0.025, marker, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(external["sample"])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("External sample")
    ax.set_ylabel("Predicted probability")
    ax.set_title("External DOI-traceable audit")
    ax.grid(axis="y", color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(d)")

    fig.tight_layout()
    return str(finalize(fig, "fig9_reproduced.pdf"))
