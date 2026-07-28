from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np

from ..style import MODEL_COLORS, MODEL_ORDER, PROTOCOL_COLORS, SCALE_COLORS, SCALE_ORDER, apply_style, model_label
from .common import clean_spines, finalize, ordered_models, panel_label, read_csv


def reproduce_figS1() -> str:
    apply_style()
    df = read_csv("dataset_summary.csv")
    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    x = np.arange(len(df))
    ax.bar(x, df["negative"], color="#4C78A8", label="Negative", linewidth=0)
    ax.bar(x, df["positive"], bottom=df["negative"], color="#F58518", label="Positive", linewidth=0)
    ax.set_xticks(x)
    ax.set_xticklabels(df["dataset"], rotation=20, ha="right")
    ax.set_ylabel("Records")
    ax.set_title("Dataset composition used in the revised manuscript")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    fig.tight_layout()
    return str(finalize(fig, "figS1_reproduced.pdf"))


def reproduce_figS3() -> str:
    apply_style()
    df = read_csv("fig5_scale_model.csv")
    models = ordered_models(df["model"].unique())
    fig, ax = plt.subplots(figsize=(4.9, 3.1))
    x = np.arange(len(SCALE_ORDER))
    for model in models:
        ranks = []
        for scale in SCALE_ORDER:
            sub = df[df["scale"] == scale].sort_values("F1", ascending=False).reset_index(drop=True)
            ranks.append(int(sub.index[sub["model"] == model][0]) + 1)
        ax.plot(x, ranks, marker="o", color=MODEL_COLORS.get(model, "#666666"), linewidth=1.2, label=model_label(model))
    ax.set_xticks(x)
    ax.set_xticklabels(SCALE_ORDER)
    ax.set_yticks(range(1, len(models) + 1))
    ax.invert_yaxis()
    ax.set_xlabel("Augmentation scale")
    ax.set_ylabel("F1 rank")
    ax.set_title("Classifier ranking across AAE scales")
    ax.grid(color="#EDEDED", linewidth=0.6)
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 0.5), loc="center left")
    clean_spines(ax)
    fig.tight_layout()
    return str(finalize(fig, "figS3_reproduced.pdf"))


def reproduce_figS4() -> str:
    apply_style()
    df = read_csv("si_hyperparameter_grid.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.8), sharey=True)
    for ax, metric, title in [
        (axes[0], "MLP_MCC", "MLP MCC"),
        (axes[1], "XGB_MCC", "XGBoost MCC"),
    ]:
        pivot = df.pivot(index="affi", columns="vir_num", values=metric).sort_index(ascending=False)
        image = ax.imshow(pivot.to_numpy(), cmap="YlOrRd", vmin=0.62, vmax=0.76, aspect="auto")
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(["2k", "5k", "20k"])
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels([f"{v:.2f}" for v in pivot.index])
        ax.set_xlabel("Virtual samples")
        ax.set_title(title)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                ax.text(j, i, f"{pivot.iloc[i, j]:.3f}", ha="center", va="center", fontsize=7)
    axes[0].set_ylabel("Membership threshold")
    fig.colorbar(image, ax=axes, fraction=0.046, pad=0.03)
    fig.subplots_adjust(left=0.10, right=0.86, bottom=0.16, top=0.84, wspace=0.22)
    return str(finalize(fig, "figS4_reproduced.pdf"))


def reproduce_figS5() -> str:
    apply_style()
    df = read_csv("leak_free_performance.csv")
    sub = df[df["protocol"] == "AAE-20k"].copy()
    models = ordered_models(sub["model"].unique())
    sub = sub.set_index("model").loc[models].reset_index()
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    x = np.arange(len(models))
    width = 0.24
    for i, metric in enumerate(["ACC", "F1", "MCC"]):
        ax.bar(x + (i - 1) * width, sub[metric], width=width, label=metric, linewidth=0)
    ax.set_xticks(x)
    ax.set_xticklabels([model_label(m) for m in models], rotation=35, ha="right")
    ax.set_ylim(0.55, 0.90)
    ax.set_ylabel("Score")
    ax.set_title("AAE-20k classifier metrics")
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis="y", color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    fig.tight_layout()
    return str(finalize(fig, "figS5_reproduced.pdf"))


def reproduce_figS6() -> str:
    apply_style()
    df = read_csv("si_classifier_significance.csv")
    models = [m for m in MODEL_ORDER if m in set(df["model"])]
    sub = df.set_index("model").loc[models].reset_index().sort_values("cohen_d")
    fig, ax = plt.subplots(figsize=(4.9, 3.0))
    ax.axvline(0, color="#999999", linewidth=0.8)
    ax.scatter(sub["cohen_d"], np.arange(len(sub)), color="#4C78A8", s=28, zorder=3)
    for y, row in enumerate(sub.itertuples()):
        ax.plot([0, row.cohen_d], [y, y], color="#C7D7EA", linewidth=1.0, zorder=1)
    ax.set_yticks(np.arange(len(sub)))
    ax.set_yticklabels([model_label(m) for m in sub["model"]])
    ax.set_xlabel("Cohen's d vs MLP")
    ax.set_title("Classifier effect-size comparison")
    ax.grid(axis="x", color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    fig.tight_layout()
    return str(finalize(fig, "figS6_reproduced.pdf"))


def reproduce_figS7() -> str:
    apply_style()
    df = read_csv("leak_free_performance.csv")
    sub = df[df["protocol"] == "AAE-20k"].set_index("model")
    models = ordered_models(sub.index)
    values = sub.loc[models, "MCC"].to_dict()

    edges: list[tuple[str, str, float]] = []
    for i, left in enumerate(models):
        for right in models[i + 1 :]:
            diff = abs(values[left] - values[right])
            if diff <= 0.055:
                edges.append((left, right, max(0.5, 1.6 - diff * 18)))

    angles = np.linspace(0, 2 * math.pi, len(models), endpoint=False)
    pos = {model: (math.cos(angle), math.sin(angle)) for model, angle in zip(models, angles)}
    fig, ax = plt.subplots(figsize=(3.7, 3.7))
    for left, right, weight in edges:
        x0, y0 = pos[left]
        x1, y1 = pos[right]
        ax.plot([x0, x1], [y0, y1], color="#D8D8D8", linewidth=weight, zorder=1)
    for model in models:
        x, y = pos[model]
        ax.scatter(x, y, s=260, color=MODEL_COLORS.get(model, "#666666"), edgecolor="white", linewidth=1.0, zorder=3)
        ax.text(x * 1.22, y * 1.22, model_label(model), ha="center", va="center", fontsize=7)
    ax.set_title("MCC-neighbourhood network")
    ax.set_axis_off()
    fig.tight_layout()
    return str(finalize(fig, "figS7_reproduced.pdf"))


def reproduce_figS8() -> str:
    apply_style()
    df = read_csv("leakage_comparison.csv")
    models = ordered_models(df["model"].unique())
    sub = df.set_index("model").loc[models].reset_index()
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    y = np.arange(len(sub))
    for idx, row in sub.iterrows():
        ax.plot([row["MCC_clean"], row["MCC_leaky"]], [idx, idx], color="#BDBDBD", linewidth=1.2)
    ax.scatter(sub["MCC_clean"], y, color="#4C78A8", s=22, label="Clean", zorder=3)
    ax.scatter(sub["MCC_leaky"], y, color="#F58518", s=22, label="Leaky", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([model_label(m) for m in sub["model"]])
    ax.set_xlabel("MCC")
    ax.set_title("Clean versus leaky protocol comparison")
    ax.legend(frameon=False)
    ax.grid(axis="x", color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    fig.tight_layout()
    return str(finalize(fig, "figS8_reproduced.pdf"))


def reproduce_figS9() -> str:
    apply_style()
    feature = read_csv("feature_ablation.csv")
    label = read_csv("label_weight_ablation.csv")
    knn = read_csv("knn_weighting.csv")
    baselines = read_csv("augmentation_baselines.csv")
    covariance = read_csv("covariance_sensitivity.csv")
    candidates = read_csv("parameter_sensitivity.csv")
    candidates = candidates[candidates["scenario_type"] == "augmentation_scale"]

    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.6))
    axes = axes.ravel()

    ax = axes[0]
    ax.barh(feature["input"], feature["MCC"], color="#4C78A8", linewidth=0)
    ax.set_xlabel("MCC")
    ax.set_title("Feature ablation")
    panel_label(ax, "(a)")
    clean_spines(ax)

    ax = axes[1]
    label = label.copy()
    label["setting"] = label["labels"] + " / weight=" + label["membership_weight"].astype(str)
    ax.barh(label["setting"], label["MCC"], color="#F58518", linewidth=0)
    ax.set_xlabel("MCC")
    ax.set_title("Label and weight ablation")
    panel_label(ax, "(b)")
    clean_spines(ax)

    ax = axes[2]
    ax.barh(knn["KNN_variant"], knn["MCC"], color="#54A24B", linewidth=0)
    ax.set_xlabel("MCC")
    ax.set_title("KNN weighting")
    panel_label(ax, "(c)")
    clean_spines(ax)

    ax = axes[3]
    ax.barh(baselines["augmentation"], baselines["MCC"], color="#B279A2", linewidth=0)
    ax.set_xlabel("MCC")
    ax.set_title("Augmentation baseline")
    panel_label(ax, "(d)")
    clean_spines(ax)

    ax = axes[4]
    ax.barh(covariance["diffusion_matrix"], covariance["MCC"], color="#E45756", linewidth=0)
    ax.set_xlabel("MCC")
    ax.set_title("Diffusion matrix")
    panel_label(ax, "(e)")
    clean_spines(ax)

    ax = axes[5]
    labels = [f"{int(v/1000)}k" for v in candidates["vir_num"]]
    ax.bar(labels, candidates["accepted_candidates"], color="#4C78A8", label="Accepted", linewidth=0)
    ax.bar(
        labels,
        candidates["rejected_candidates"],
        bottom=candidates["accepted_candidates"],
        color="#C7D7EA",
        label="Rejected",
        linewidth=0,
    )
    ax.set_ylabel("Candidates")
    ax.set_title("Candidate accounting")
    ax.legend(frameon=False)
    panel_label(ax, "(f)")
    clean_spines(ax)

    for ax in axes:
        ax.grid(axis="x" if ax is not axes[5] else "y", color="#EDEDED", linewidth=0.6)
    fig.tight_layout()
    return str(finalize(fig, "figS9_reproduced.pdf"))


def reproduce_all_si_figures() -> list[str]:
    return [
        reproduce_figS1(),
        reproduce_figS3(),
        reproduce_figS4(),
        reproduce_figS5(),
        reproduce_figS6(),
        reproduce_figS7(),
        reproduce_figS8(),
        reproduce_figS9(),
    ]
