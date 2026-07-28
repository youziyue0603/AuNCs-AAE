from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import INTERMEDIATE_DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR


def processed_path(name: str | Path) -> Path:
    """Return a path inside ``data/processed``."""

    path = Path(name)
    return path if path.is_absolute() else PROCESSED_DATA_DIR / path


def raw_path(name: str | Path) -> Path:
    """Return a path inside ``data/raw``."""

    path = Path(name)
    return path if path.is_absolute() else RAW_DATA_DIR / path


def intermediate_path(name: str | Path) -> Path:
    """Return a path inside ``data/intermediate``."""

    path = Path(name)
    return path if path.is_absolute() else INTERMEDIATE_DATA_DIR / path


def read_processed_csv(name: str | Path) -> pd.DataFrame:
    return pd.read_csv(processed_path(name))


def read_intermediate_csv(name: str | Path) -> pd.DataFrame:
    return pd.read_csv(intermediate_path(name))


def read_ideal_sheet(sheet_name: str) -> pd.DataFrame:
    return pd.read_excel(processed_path("ideal_scenario.xlsx"), sheet_name=sheet_name)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> pd.DataFrame:
    return read_processed_csv("source_manifest.csv")


def iter_raw_workbooks() -> Iterable[Path]:
    yield from sorted(RAW_DATA_DIR.glob("*.xls*"))


def verify_raw_against_manifest() -> pd.DataFrame:
    """Verify copied raw workbooks against the manuscript source manifest."""

    manifest = load_manifest()
    raw_manifest = manifest[manifest["role"].str.startswith("canonical_", na=False)].copy()
    raw_manifest["matched_file"] = ""
    raw_manifest["actual_sha256"] = ""
    raw_manifest["actual_bytes"] = 0
    raw_manifest["ok"] = False

    workbook_rows: list[dict[str, object]] = []
    for workbook in iter_raw_workbooks():
        workbook_rows.append(
            {
                "path": workbook,
                "sha256": sha256_file(workbook),
                "bytes": workbook.stat().st_size,
            }
        )

    for idx, row in raw_manifest.iterrows():
        matches = [
            item
            for item in workbook_rows
            if item["sha256"] == row["sha256"] and int(item["bytes"]) == int(row["bytes"])
        ]
        if matches:
            raw_manifest.at[idx, "matched_file"] = Path(matches[0]["path"]).name
            raw_manifest.at[idx, "actual_sha256"] = matches[0]["sha256"]
            raw_manifest.at[idx, "actual_bytes"] = matches[0]["bytes"]
            raw_manifest.at[idx, "ok"] = True

    return raw_manifest[
        ["role", "relative_path", "matched_file", "bytes", "actual_bytes", "sha256", "actual_sha256", "ok"]
    ]


def verify_intermediate_against_manifest() -> pd.DataFrame:
    """Verify copied computed result files against the manuscript source manifest."""

    manifest = load_manifest()
    rows = manifest[manifest["role"].eq("existing_computed_result")].copy()
    rows["copied_path"] = ""
    rows["actual_sha256"] = ""
    rows["actual_bytes"] = 0
    rows["ok"] = False
    for idx, row in rows.iterrows():
        copied = INTERMEDIATE_DATA_DIR / Path(row["relative_path"])
        rows.at[idx, "copied_path"] = str(copied.relative_to(INTERMEDIATE_DATA_DIR)) if copied.exists() else ""
        if copied.exists():
            rows.at[idx, "actual_sha256"] = sha256_file(copied)
            rows.at[idx, "actual_bytes"] = copied.stat().st_size
            rows.at[idx, "ok"] = (
                rows.at[idx, "actual_sha256"] == row["sha256"]
                and int(rows.at[idx, "actual_bytes"]) == int(row["bytes"])
            )
    return rows[["role", "relative_path", "copied_path", "bytes", "actual_bytes", "sha256", "actual_sha256", "ok"]]


def find_raw_workbook_by_role(role: str) -> Path:
    manifest = load_manifest()
    row = manifest[manifest["role"].eq(role)].iloc[0]
    expected_sha = row["sha256"]
    expected_bytes = int(row["bytes"])
    for workbook in iter_raw_workbooks():
        if workbook.stat().st_size == expected_bytes and sha256_file(workbook) == expected_sha:
            return workbook
    raise FileNotFoundError(f"No raw workbook matched manifest role {role!r}.")


def load_workbook_xy(
    workbook: str | Path,
    feature_sheet: str = "features_c",
    label_sheet: str = "labels",
    label_column: str = "class",
) -> tuple[pd.DataFrame, pd.Series]:
    """Load a numeric feature matrix and a label vector from an Excel workbook.

    The manuscript uses Excel workbooks with a ``features_c`` sheet and a
    separate ``labels`` sheet. This helper keeps that convention explicit and
    filters the feature matrix to numeric columns for model training.
    """

    path = raw_path(workbook)
    features = pd.read_excel(path, sheet_name=feature_sheet)
    labels = pd.read_excel(path, sheet_name=label_sheet)
    if label_column not in labels.columns:
        raise KeyError(f"Label column {label_column!r} not found in {path.name}:{label_sheet}")
    x_numeric = features.select_dtypes(include="number").copy()
    y = labels[label_column].astype(int).copy()
    if len(x_numeric) != len(y):
        raise ValueError(f"Feature rows ({len(x_numeric)}) and labels ({len(y)}) do not match.")
    return x_numeric, y
