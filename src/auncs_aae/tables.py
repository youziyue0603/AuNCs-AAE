from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import OUTPUT_TABLES_DIR
from .data_io import read_processed_csv


def _write(df: pd.DataFrame, name: str) -> str:
    OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_TABLES_DIR / name
    df.to_csv(path, index=False)
    return str(path)


def main_table1_performance() -> pd.DataFrame:
    df = read_processed_csv("leak_free_performance.csv").copy()
    metric_cols = [c for c in df.columns if c in {"ACC", "ACC_SD", "F1", "F1_SD", "MCC", "MCC_SD"}]
    df[metric_cols] = df[metric_cols].round(3)
    return df


def main_table2_relative_gain() -> pd.DataFrame:
    perf = read_processed_csv("leak_free_performance.csv")
    no_aug = perf[perf["protocol"] == "No augmentation"].set_index("model")
    aae = perf[perf["protocol"] == "AAE-20k"].set_index("model")
    rows = []
    for model in sorted(set(no_aug.index) & set(aae.index)):
        row = {"model": model}
        for metric in ["ACC", "F1", "MCC"]:
            base = float(no_aug.loc[model, metric])
            revised = float(aae.loc[model, metric])
            row[f"{metric}_no_aug"] = base
            row[f"{metric}_AAE20k"] = revised
            row[f"{metric}_absolute_gain"] = revised - base
            row[f"{metric}_relative_gain_percent"] = ((revised - base) / base * 100.0) if base else float("nan")
        rows.append(row)
    out = pd.DataFrame(rows)
    numeric = out.select_dtypes(include="number").columns
    out[numeric] = out[numeric].round(3)
    return out


def main_table3_scale_summary() -> pd.DataFrame:
    df = read_processed_csv("si_scale_best.csv").copy()
    metric_cols = [c for c in df.columns if c in {"ACC", "ACC_SD", "F1", "F1_SD", "MCC", "MCC_SD"}]
    df[metric_cols] = df[metric_cols].round(3)
    return df


def table_s9_method_ablation() -> pd.DataFrame:
    parts = []
    mapping = [
        ("Feature-set ablation", "feature_ablation.csv", "input"),
        ("Label/weight ablation", "label_weight_ablation.csv", None),
        ("KNN weighting", "knn_weighting.csv", "KNN_variant"),
        ("Augmentation baseline", "augmentation_baselines.csv", "augmentation"),
        ("Diffusion matrix", "covariance_sensitivity.csv", "diffusion_matrix"),
    ]
    for analysis, file_name, setting_col in mapping:
        df = read_processed_csv(file_name).copy()
        if setting_col is None:
            df["setting"] = df["labels"].astype(str) + "; membership_weight=" + df["membership_weight"].astype(str)
        else:
            df["setting"] = df[setting_col].astype(str)
        keep = ["setting", "ACC", "F1", "MCC", "local_anchor"]
        part = df[keep].copy()
        part.insert(0, "analysis", analysis)
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out[["ACC", "F1", "MCC"]] = out[["ACC", "F1", "MCC"]].round(3)
    return out


def table_index() -> pd.DataFrame:
    rows = [
        ("Main Table 1", "main_table1_performance.csv", "Leak-free classifier performance"),
        ("Main Table 2", "main_table2_relative_gain.csv", "AAE-20k gains relative to no augmentation"),
        ("Main Table 3", "main_table3_scale_summary.csv", "Best model across augmentation scales"),
        ("Table S1", "si_seed_sensitivity.csv", "Seed sensitivity"),
        ("Table S2", "si_scale_best.csv", "Scale-wise best model summary"),
        ("Table S3", "si_hyperparameter_grid.csv", "Membership threshold/scale hyperparameter grid"),
        ("Table S4", "si_classifier_significance.csv", "Classifier significance/effect-size comparison"),
        ("Table S5", "external_validation_audit.csv", "External DOI audit records"),
        ("Table S6", "si_lro_models.csv", "Grouped generalisation model summary"),
        ("Table S7", "si_calibration_original.csv", "Calibration on original records"),
        ("Table S8", "leakage_comparison.csv", "Clean versus leaky protocol comparison"),
        ("Table S9", "table_S9_method_ablation.csv", "Merged ablation analyses"),
        ("Table S10", "parameter_sensitivity.csv", "AAE parameter and candidate accounting"),
        ("Table S11", "group_generalization.csv", "Grouped generalisation protocol summary"),
        ("Table S12", "external_validation_audit.csv", "DOI-traceable external audit with solvent/pH/selection fields"),
        ("Table S13", "tree_stability.csv", "Decision-tree stability"),
        ("Table S14", "shap_importance.csv", "SHAP feature importance"),
        ("Table S15", "symbolic_regression.csv", "Symbolic regression baseline"),
        ("Table S16", "dataset_summary.csv", "Dataset summary"),
    ]
    return pd.DataFrame(rows, columns=["manuscript_table", "source_file", "content"])


def export_all_tables() -> list[str]:
    outputs = [
        _write(main_table1_performance(), "main_table1_performance.csv"),
        _write(main_table2_relative_gain(), "main_table2_relative_gain.csv"),
        _write(main_table3_scale_summary(), "main_table3_scale_summary.csv"),
        _write(table_s9_method_ablation(), "table_S9_method_ablation.csv"),
        _write(table_index(), "manuscript_table_index.csv"),
    ]

    direct_files = [
        "si_seed_sensitivity.csv",
        "si_scale_best.csv",
        "si_hyperparameter_grid.csv",
        "si_classifier_significance.csv",
        "external_validation_audit.csv",
        "si_lro_models.csv",
        "si_calibration_original.csv",
        "leakage_comparison.csv",
        "parameter_sensitivity.csv",
        "group_generalization.csv",
        "tree_stability.csv",
        "shap_importance.csv",
        "symbolic_regression.csv",
        "dataset_summary.csv",
    ]
    for file_name in direct_files:
        outputs.append(_write(read_processed_csv(file_name), file_name))
    return outputs
