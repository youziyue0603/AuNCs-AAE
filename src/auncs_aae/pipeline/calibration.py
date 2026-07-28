from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, log_loss


def expected_calibration_error(y_true, prob, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true)
    prob = np.asarray(prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(prob)
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (prob >= low) & (prob < high if high < 1.0 else prob <= high)
        if np.any(mask):
            ece += np.mean(mask) * abs(float(np.mean(prob[mask])) - float(np.mean(y_true[mask])))
    return float(ece if total else np.nan)


def calibration_metrics(y_true, prob) -> dict[str, float]:
    return {
        "Brier": float(brier_score_loss(y_true, prob)),
        "ECE": expected_calibration_error(y_true, prob),
        "NLL": float(log_loss(y_true, prob, labels=[0, 1])),
    }


def reliability_curve(y_true, prob, n_bins: int = 5) -> tuple[np.ndarray, np.ndarray]:
    observed, predicted = calibration_curve(y_true, prob, n_bins=n_bins, strategy="uniform")
    return predicted, observed


def make_calibrator(base_estimator, method: str = "sigmoid", cv: int = 3) -> CalibratedClassifierCV:
    if method.lower() in {"platt", "sigmoid"}:
        method = "sigmoid"
    elif method.lower() == "isotonic":
        method = "isotonic"
    else:
        raise ValueError("method must be 'Platt'/'sigmoid' or 'isotonic'.")
    return CalibratedClassifierCV(base_estimator, method=method, cv=cv)
