from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import PROCESSED_DATA_DIR
from .data_io import read_processed_csv, verify_intermediate_against_manifest, verify_raw_against_manifest


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


def _close(actual: float, expected: float, tol: float = 1e-6) -> bool:
    return abs(float(actual) - float(expected)) <= tol


def _record(results: list[CheckResult], name: str, condition: bool, detail: str) -> None:
    results.append(CheckResult(name=name, passed=bool(condition), detail=detail))


def _contains_hypothetical() -> list[Path]:
    hits: list[Path] = []
    for path in PROCESSED_DATA_DIR.glob("*"):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".json", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "hypothetical" in text.lower():
            hits.append(path)
    return hits


def run_all_checks() -> pd.DataFrame:
    results: list[CheckResult] = []

    raw_check = verify_raw_against_manifest()
    _record(
        results,
        "raw_workbook_sha256",
        bool(raw_check["ok"].all()),
        f"{int(raw_check['ok'].sum())}/{len(raw_check)} canonical raw workbooks matched source_manifest.csv",
    )

    intermediate_check = verify_intermediate_against_manifest()
    _record(
        results,
        "intermediate_result_sha256",
        bool(intermediate_check["ok"].all()),
        f"{int(intermediate_check['ok'].sum())}/{len(intermediate_check)} computed result files matched source_manifest.csv",
    )

    hits = _contains_hypothetical()
    _record(results, "no_hypothetical_processed_data", not hits, ", ".join(path.name for path in hits) or "no hits")

    dataset = read_processed_csv("dataset_summary.csv")
    full = dataset[dataset["dataset"] == "Full Au NC set"].iloc[0]
    au25 = dataset[dataset["dataset"] == "Aqueous Au25 subset"].iloc[0]
    external = dataset[dataset["dataset"] == "External literature formulations"].iloc[0]
    _record(results, "dataset_54_counts", full["n"] == 54 and full["negative"] == 28 and full["positive"] == 26, str(full.to_dict()))
    _record(results, "dataset_34_counts", au25["n"] == 34 and au25["negative"] == 22 and au25["positive"] == 12, str(au25.to_dict()))
    _record(results, "external_9_count", external["n"] == 9, str(external.to_dict()))

    perf = read_processed_csv("leak_free_performance.csv")
    no_log = perf[(perf["protocol"] == "No augmentation") & (perf["model"] == "Logistic")].iloc[0]
    aae_log = perf[(perf["protocol"] == "AAE-20k") & (perf["model"] == "Logistic")].iloc[0]
    _record(results, "logistic_no_aug_mcc", _close(no_log["MCC"], 0.728944, 1e-6), f"MCC={no_log['MCC']:.6f}")
    _record(
        results,
        "logistic_aae20k_metrics",
        _close(aae_log["ACC"], 0.864, 1e-9) and _close(aae_log["F1"], 0.862, 1e-9) and _close(aae_log["MCC"], 0.758, 1e-9),
        f"ACC/F1/MCC={aae_log['ACC']:.3f}/{aae_log['F1']:.3f}/{aae_log['MCC']:.3f}",
    )

    sensitivity = read_processed_csv("parameter_sensitivity.csv")
    row_20k = sensitivity[(sensitivity["scenario_type"] == "augmentation_scale") & (sensitivity["vir_num"] == 20000)].iloc[0]
    _record(
        results,
        "candidate_accounting_20k",
        int(row_20k["candidates_generated"]) == 40122
        and int(row_20k["accepted_candidates"]) == 20000
        and int(row_20k["rejected_candidates"]) == 20122,
        f"generated/accepted/rejected={int(row_20k['candidates_generated'])}/{int(row_20k['accepted_candidates'])}/{int(row_20k['rejected_candidates'])}",
    )

    group = read_processed_csv("group_generalization.csv")
    expected_group_mcc = {
        "Leave-one-ligand-out": 0.579,
        "Leave-one-publication-out": 0.526,
        "Leave-region-out": 0.652,
    }
    for protocol, expected in expected_group_mcc.items():
        actual = group[(group["protocol"] == protocol) & (group["augmentation"] == "AAE")]["MCC"].iloc[0]
        _record(results, f"group_mcc_{protocol}", _close(actual, expected, 1e-9), f"MCC={actual:.3f}")

    calibration = read_processed_csv("calibration.csv")
    platt = calibration[
        (calibration["row_type"] == "summary")
        & (calibration["model"] == "MLP")
        & (calibration["vir_num"] == 20000)
        & (calibration["calibration"] == "Platt")
    ].iloc[0]
    isotonic = calibration[
        (calibration["row_type"] == "summary")
        & (calibration["model"] == "MLP")
        & (calibration["vir_num"] == 20000)
        & (calibration["calibration"] == "isotonic")
    ].iloc[0]
    _record(
        results,
        "mlp_platt_calibration",
        _close(platt["Brier"], 0.145, 1e-9) and _close(platt["NLL"], 0.447, 1e-9),
        f"Brier/NLL={platt['Brier']:.3f}/{platt['NLL']:.3f}",
    )
    _record(results, "mlp_isotonic_ece", _close(isotonic["ECE"], 0.103, 1e-9), f"ECE={isotonic['ECE']:.3f}")

    audit = read_processed_csv("external_validation_audit.csv")
    audit_correct = (audit["observed_label"].astype(int) == audit["predicted_label"].astype(int)).sum()
    exact_overlap = audit["exact_overlap_with_54"].astype(str).str.lower().isin({"true", "1", "yes"})
    _record(
        results,
        "external_audit_traceability",
        audit["doi"].notna().all() and not exact_overlap.any() and int(audit_correct) == 9,
        f"doi_complete={audit['doi'].notna().all()}, exact_overlap_any={exact_overlap.any()}, correct={int(audit_correct)}/9",
    )

    symbolic = read_processed_csv("symbolic_regression.csv")
    sr = symbolic[symbolic["model"] == "Symbolic regression"].iloc[0]
    _record(results, "symbolic_regression_mcc", _close(sr["MCC"], 0.508, 1e-9), f"MCC={sr['MCC']:.3f}")

    frame = pd.DataFrame([r.__dict__ for r in results])
    return frame
