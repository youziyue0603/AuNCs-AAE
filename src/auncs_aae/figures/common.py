from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import OUTPUT_FIGURES_DIR
from ..data_io import read_processed_csv
from ..style import MODEL_COLORS, MODEL_ORDER, apply_style, model_label, save_pdf


def output_path(name: str) -> Path:
    return OUTPUT_FIGURES_DIR / name


def panel_label(ax: plt.Axes, label: str) -> None:
    if getattr(ax, "name", "") == "3d":
        ax.text2D(
            -0.12,
            1.08,
            label,
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
            ha="left",
        )
    else:
        ax.text(
            -0.12,
            1.08,
            label,
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
            ha="left",
        )


def ordered_models(models) -> list[str]:
    present = set(models)
    return [model for model in MODEL_ORDER if model in present] + sorted(present - set(MODEL_ORDER))


def model_color(model: str) -> str:
    return MODEL_COLORS.get(model, "#555555")


def clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def set_metric_ylim(ax: plt.Axes, values, pad: float = 0.04) -> None:
    arr = np.asarray(values, dtype=float)
    lo = max(0.0, float(np.nanmin(arr)) - pad)
    hi = min(1.0, float(np.nanmax(arr)) + pad)
    ax.set_ylim(lo, hi)


def read_csv(name: str) -> pd.DataFrame:
    return read_processed_csv(name)


def finalize(fig: plt.Figure, name: str) -> Path:
    apply_style()
    return save_pdf(fig, output_path(name))


def pretty_xtick_models(ax: plt.Axes, models: list[str], rotation: int = 35) -> None:
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([model_label(m) for m in models], rotation=rotation, ha="right")
