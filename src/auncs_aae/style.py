from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import rcParams


MODEL_ORDER = [
    "Logistic",
    "GBE",
    "DecisionTree",
    "MLP",
    "XGBoost",
    "KNN",
    "RF",
    "SVC",
]

MODEL_DISPLAY = {
    "DecisionTree": "Decision Tree",
    "GBE": "GBE",
    "KNN": "KNN",
    "Logistic": "Logistic",
    "MLP": "MLP",
    "RF": "RF",
    "SVC": "SVC",
    "XGBoost": "XGBoost",
}

MODEL_COLORS = {
    "Logistic": "#3B3B78",
    "GBE": "#B33A4A",
    "DecisionTree": "#6B5B95",
    "MLP": "#2FA7BD",
    "XGBoost": "#3867A6",
    "KNN": "#3CA65A",
    "RF": "#E6862A",
    "SVC": "#1B998B",
}

PROTOCOL_COLORS = {
    "No augmentation": "#4C78A8",
    "AAE-20k": "#F58518",
    "AAE": "#F58518",
}

SCALE_ORDER = ["2k", "5k", "20k", "50k"]
SCALE_TO_VIR = {"2k": 2000, "5k": 5000, "20k": 20000, "50k": 50000}
SCALE_COLORS = {
    "2k": "#FCE3EC",
    "5k": "#F6ADC4",
    "20k": "#E94F7A",
    "50k": "#9E2F50",
}


def apply_style() -> None:
    rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "figure.dpi": 300,
            "savefig.dpi": 600,
        }
    )


def model_label(name: str) -> str:
    return MODEL_DISPLAY.get(name, name)


def save_pdf(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", transparent=False)
    plt.close(fig)
    return path
