from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree

from ..data_io import find_raw_workbook_by_role, load_workbook_xy, read_intermediate_csv, read_processed_csv
from ..style import apply_style
from .common import clean_spines, finalize, panel_label


def _load_au25_matrix() -> tuple[pd.DataFrame, pd.Series]:
    workbook = find_raw_workbook_by_role("canonical_34_dataset")
    x, y = load_workbook_xy(workbook, feature_sheet="features_c", label_sheet="labels", label_column="class")
    if "HAuCl4 (umol/ml)" in x.columns and "RA (umol/ml)" in x.columns:
        x = x.copy()
        x["HAuCl4/RA"] = x["HAuCl4 (umol/ml)"] / x["RA (umol/ml)"].replace(0, np.nan)
        x["HAuCl4/RA"] = x["HAuCl4/RA"].replace([np.inf, -np.inf], np.nan).fillna(x["HAuCl4/RA"].median())
    return x, y


def _node_depths(children_left: np.ndarray, children_right: np.ndarray) -> np.ndarray:
    depths = np.zeros(children_left.shape[0], dtype=int)
    stack = [(0, 0)]
    while stack:
        node, depth = stack.pop()
        depths[node] = depth
        left = children_left[node]
        right = children_right[node]
        if left != right:
            stack.append((left, depth + 1))
            stack.append((right, depth + 1))
    return depths


def _depth_profile(tree_model: DecisionTreeClassifier) -> pd.DataFrame:
    tree = tree_model.tree_
    depths = _node_depths(tree.children_left, tree.children_right)
    rows = []
    for depth in sorted(set(depths)):
        node_idx = np.where(depths == depth)[0]
        rows.append(
            {
                "depth": depth,
                "mean_impurity": float(np.mean(tree.impurity[node_idx])),
                "mean_samples": float(np.mean(tree.weighted_n_node_samples[node_idx])),
            }
        )
    return pd.DataFrame(rows)


def _manuscript_feature_importance() -> pd.DataFrame:
    """Feature-importance values stated in the revised manuscript text."""

    return pd.DataFrame(
        {
            "feature": [
                "Ligand type",
                "Temperature",
                "HAuCl4 concentration",
                "pH",
                "Ligand concentration",
                "HAuCl4/RA ratio",
            ],
            "importance_percent": [56.86, 15.29, 11.55, 6.50, 5.88, 2.36],
        }
    )


def reproduce_fig6() -> str:
    """Reproduce the decision-tree analysis panels for the Au25 subset."""

    apply_style()
    x, y = _load_au25_matrix()
    gini_tree = DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    ).fit(x, y)
    entropy_tree = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    ).fit(x, y)
    gini_profile = _depth_profile(gini_tree)
    entropy_profile = _depth_profile(entropy_tree)
    rule_summary = read_intermediate_csv("code/out/34/rule_split_summary_34.csv")
    importance = _manuscript_feature_importance().sort_values("importance_percent")

    fig = plt.figure(figsize=(7.2, 7.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0], width_ratios=[1.35, 1.0], hspace=0.45, wspace=0.35)

    ax = fig.add_subplot(gs[0, :])
    plot_tree(
        gini_tree,
        feature_names=[str(c) for c in x.columns],
        class_names=["Class 0", "Class 1"],
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        fontsize=6,
        max_depth=3,
        ax=ax,
    )
    ax.set_title("Depth-constrained descriptive tree fitted on the 34-sample Au25 subset")
    panel_label(ax, "(a)")

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(gini_profile["depth"], gini_profile["mean_impurity"], marker="o", color="#4C78A8", label="Gini")
    ax.plot(entropy_profile["depth"], entropy_profile["mean_impurity"], marker="s", color="#F58518", label="Entropy")
    purity = 1.0 - (rule_summary[["n0", "n1"]].max(axis=1) / rule_summary["n_total"])
    ax.scatter(
        np.linspace(0.15, 3.85, len(purity)),
        purity,
        s=np.sqrt(rule_summary["n_total"]) * 2.5,
        color="#9ECAE1",
        edgecolor="white",
        linewidth=0.4,
        alpha=0.65,
        label="Rule impurity",
    )
    ax.set_xlabel("Tree depth / rule ordering")
    ax.set_ylabel("Impurity")
    ax.set_title("Impurity profile and terminal-rule purity")
    ax.legend(frameon=False)
    ax.grid(color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(b)")

    ax = fig.add_subplot(gs[1, 1])
    ax.barh(importance["feature"], importance["importance_percent"], color="#F58518", linewidth=0)
    ax.set_xlabel("Gini importance (%)")
    ax.set_title("Feature-importance ranking stated in the manuscript")
    ax.grid(axis="x", color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(c)")

    return str(finalize(fig, "fig6_reproduced.pdf"))
