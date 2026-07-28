from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..style import MODEL_COLORS, PROTOCOL_COLORS, apply_style, model_label
from .common import clean_spines, finalize, ordered_models, panel_label, read_csv


def reproduce_fig4() -> str:
    """Reproduce the data-driven performance comparison figure."""

    apply_style()
    perf = read_csv("leak_free_performance.csv")
    curves = read_csv("fig4_curve_points.csv")
    models = ordered_models(perf["model"].unique())
    protocols = ["No augmentation", "AAE-20k"]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))

    ax = axes[0, 0]
    width = 0.36
    x = np.arange(len(models))
    for i, protocol in enumerate(protocols):
        sub = perf[perf["protocol"] == protocol].set_index("model").loc[models]
        pos = x + (i - 0.5) * width
        ax.bar(
            pos,
            sub["MCC"],
            width=width,
            yerr=sub["MCC_SD"],
            color=PROTOCOL_COLORS[protocol],
            alpha=0.86,
            capsize=2,
            label=protocol,
            linewidth=0,
        )
    ax.set_ylabel("MCC")
    ax.set_title("Leak-free 5-fold MCC")
    ax.set_xticks(x)
    ax.set_xticklabels([model_label(m) for m in models], rotation=35, ha="right")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(a)")

    ax = axes[0, 1]
    wide = perf.pivot(index="model", columns="protocol", values="MCC").loc[models]
    delta = wide["AAE-20k"] - wide["No augmentation"]
    ax.bar(np.arange(len(models)), delta, color=[MODEL_COLORS.get(m, "#666666") for m in models], linewidth=0)
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.set_ylabel("ΔMCC")
    ax.set_title("AAE-20k minus no augmentation")
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels([model_label(m) for m in models], rotation=35, ha="right")
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(b)")

    for ax, curve_name, label in [(axes[1, 0], "ROC", "(c)"), (axes[1, 1], "PR", "(d)")]:
        for protocol in protocols:
            for model in models:
                sub = curves[
                    (curves["protocol"] == protocol)
                    & (curves["model"] == model)
                    & (curves["curve"] == curve_name)
                ]
                if sub.empty:
                    continue
                linestyle = "-" if protocol == "AAE-20k" else "--"
                alpha = 0.92 if protocol == "AAE-20k" else 0.42
                ax.plot(
                    sub["x"],
                    sub["y"],
                    color=MODEL_COLORS.get(model, "#666666"),
                    linestyle=linestyle,
                    linewidth=1.15,
                    alpha=alpha,
                )
        ax.set_xlabel("False positive rate" if curve_name == "ROC" else "Recall")
        ax.set_ylabel("True positive rate" if curve_name == "ROC" else "Precision")
        ax.set_title(f"{curve_name} trajectories")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(color="#EDEDED", linewidth=0.6)
        clean_spines(ax)
        panel_label(ax, label)

    handles = [
        plt.Line2D([0], [0], color="#333333", linestyle="--", label="No augmentation"),
        plt.Line2D([0], [0], color="#333333", linestyle="-", label="AAE-20k"),
    ]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return str(finalize(fig, "fig4_reproduced.pdf"))
