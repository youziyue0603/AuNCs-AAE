from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.neighbors import NearestNeighbors

from ..data_io import find_raw_workbook_by_role, load_workbook_xy, read_intermediate_csv
from ..style import apply_style
from .common import clean_spines, finalize, panel_label


def _load_au25_conditions() -> pd.DataFrame:
    workbook = find_raw_workbook_by_role("canonical_34_dataset")
    x, y = load_workbook_xy(workbook, feature_sheet="features_c", label_sheet="labels", label_column="class")
    data = x.copy()
    data["class"] = y.to_numpy()
    data["HAuCl4/RA"] = data["HAuCl4 (umol/ml)"] / data["RA (umol/ml)"].replace(0, np.nan)
    data["HAuCl4/RA"] = data["HAuCl4/RA"].replace([np.inf, -np.inf], np.nan).fillna(data["HAuCl4/RA"].median())
    return data


def _nearest_grid_probability(grid: pd.DataFrame, points: pd.DataFrame) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(grid[["pH", "temp_C"]])
    idx = nn.kneighbors(
        points[["pH", "temp (degree C)"]].rename(columns={"temp (degree C)": "temp_C"}),
        return_distance=False,
    ).ravel()
    return grid["prob_mean"].to_numpy()[idx]


def reproduce_fig7() -> str:
    """Reproduce condition-window and probability-mapping diagnostics."""

    apply_style()
    grid = read_intermediate_csv("code/out/54/uncertainty_map_grid.csv")
    data = _load_au25_conditions()
    data = data.copy()
    data["probability"] = _nearest_grid_probability(grid, data)
    data["probability_bin"] = pd.cut(
        data["probability"],
        bins=[-np.inf, 0.35, 0.55, np.inf],
        labels=["Low", "Medium", "High"],
    )

    fig = plt.figure(figsize=(7.2, 7.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.95], hspace=0.55, wspace=0.35)

    ax = fig.add_subplot(gs[0, 0])
    pivot = grid.pivot(index="temp_C", columns="pH", values="prob_mean").sort_index()
    im = ax.imshow(
        pivot.to_numpy(),
        origin="lower",
        aspect="auto",
        extent=[pivot.columns.min(), pivot.columns.max(), pivot.index.min(), pivot.index.max()],
        cmap="YlGnBu",
        vmin=0.25,
        vmax=0.60,
    )
    ax.set_xlabel("pH")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("pH-temperature probability map")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Predicted probability")
    panel_label(ax, "(a)")

    ax = fig.add_subplot(gs[0, 1], projection="3d")
    scatter = ax.scatter(
        data["ligand (umol/ml)"],
        data["HAuCl4 (umol/ml)"],
        data["HAuCl4/RA"],
        s=25 + data["temp (degree C)"] * 0.8,
        c=data["pH"],
        cmap="viridis",
        edgecolor="white",
        linewidth=0.4,
        alpha=0.88,
    )
    ax.set_xlabel("Ligand")
    ax.set_ylabel("HAuCl4")
    ax.set_zlabel("HAuCl4/RA")
    ax.set_title("5D condition scatter")
    fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.08, label="pH")
    panel_label(ax, "(b)")

    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(
        pivot.to_numpy(),
        origin="lower",
        aspect="auto",
        extent=[pivot.columns.min(), pivot.columns.max(), pivot.index.min(), pivot.index.max()],
        cmap="YlGnBu",
        vmin=0.25,
        vmax=0.60,
        alpha=0.75,
    )
    success = data["class"].astype(int) == 1
    ax.scatter(
        data.loc[~success, "pH"],
        data.loc[~success, "temp (degree C)"],
        marker="x",
        color="#B33A4A",
        s=32,
        label="Class 0",
    )
    ax.scatter(
        data.loc[success, "pH"],
        data.loc[success, "temp (degree C)"],
        marker="o",
        color="#F58518",
        edgecolor="white",
        linewidth=0.4,
        s=32,
        label="Class 1",
    )
    ax.set_xlabel("pH")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Experimental outcomes overlaid")
    ax.legend(frameon=False)
    panel_label(ax, "(c)")

    ax = fig.add_subplot(gs[1, 1])
    variables = ["pH", "temp (degree C)", "ligand (umol/ml)", "HAuCl4 (umol/ml)"]
    positions = np.arange(len(variables))
    offsets = {"Low": -0.22, "Medium": 0.0, "High": 0.22}
    colors = {"Low": "#4C78A8", "Medium": "#BDBDBD", "High": "#F58518"}
    for label, offset in offsets.items():
        subset = data[data["probability_bin"] == label]
        values = [subset[var].dropna().to_numpy() for var in variables]
        bp = ax.boxplot(values, positions=positions + offset, widths=0.18, patch_artist=True, manage_ticks=False)
        for patch in bp["boxes"]:
            patch.set_facecolor(colors[label])
            patch.set_alpha(0.55)
            patch.set_linewidth(0.6)
        for element in ["whiskers", "caps", "medians"]:
            for artist in bp[element]:
                artist.set_linewidth(0.6)
                artist.set_color("#555555")
    ax.set_xticks(positions)
    ax.set_xticklabels(["pH", "Temp", "Ligand", "HAuCl4"], rotation=20, ha="right")
    ax.set_title("Parameter distributions by probability bin")
    ax.grid(axis="y", color="#EDEDED", linewidth=0.6)
    clean_spines(ax)
    panel_label(ax, "(d)")

    ax = fig.add_subplot(gs[2, :])
    corr_vars = ["pH", "temp (degree C)", "ligand (umol/ml)", "HAuCl4 (umol/ml)", "RA (umol/ml)", "HAuCl4/RA", "class"]
    corr = data[corr_vars].corr(numeric_only=True)
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr_vars)))
    ax.set_yticks(np.arange(len(corr_vars)))
    labels = ["pH", "Temp", "Ligand", "HAuCl4", "RA", "Ratio", "Class"]
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title("Condition-correlation matrix")
    fig.colorbar(im, ax=ax, fraction=0.022, pad=0.02)
    panel_label(ax, "(e)")

    return str(finalize(fig, "fig7_reproduced.pdf"))
