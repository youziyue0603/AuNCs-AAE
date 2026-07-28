from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .aae import AAEConfig, FoldLocalAAEGenerator
from .metrics import classification_metrics, summarize_metric_frame
from .models import build_classifier


@dataclass
class FoldLocalRun:
    fold_metrics: pd.DataFrame
    summary: pd.DataFrame


def evaluate_fold_local_aae(
    x: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    model_names: list[str] | None = None,
    n_splits: int = 5,
    augment: int = 0,
    random_state: int = 42,
    aae_config: AAEConfig | None = None,
) -> FoldLocalRun:
    """Evaluate classifiers with a fold-local, leakage-safe AAE protocol.

    For each cross-validation fold, scalers, AAE generator, virtual samples,
    classifier, and optional calibration are fitted only on the training fold.
    The held-out fold is transformed with training-fold parameters only.
    """

    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    if model_names is None:
        model_names = ["Logistic", "GBE", "DecisionTree", "MLP", "XGBoost", "KNN", "RF", "SVC"]
    if len(x_arr) != len(y_arr):
        raise ValueError("x and y lengths do not match.")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: list[dict[str, object]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(x_arr, y_arr), start=1):
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_arr[train_idx])
        x_test = scaler.transform(x_arr[test_idx])
        y_train = y_arr[train_idx]
        y_test = y_arr[test_idx]

        if augment > 0:
            cfg = aae_config or AAEConfig(random_state=random_state + fold_idx)
            generator = FoldLocalAAEGenerator(cfg).fit(x_train, y_train)
            x_virtual, y_virtual, membership = generator.augment(augment)
            x_fit = np.vstack([x_train, x_virtual])
            y_fit = np.concatenate([y_train, y_virtual])
            sample_weight = np.concatenate([np.ones_like(y_train, dtype=float), membership])
            protocol = f"AAE-{augment // 1000}k" if augment >= 1000 else f"AAE-{augment}"
        else:
            x_fit = x_train
            y_fit = y_train
            sample_weight = None
            protocol = "No augmentation"

        for model_name in model_names:
            model = clone(build_classifier(model_name, random_state=random_state + fold_idx))
            try:
                model.fit(x_fit, y_fit, sample_weight=sample_weight)
            except TypeError:
                model.fit(x_fit, y_fit)
            y_pred = model.predict(x_test)
            metric_values = classification_metrics(y_test, y_pred)
            rows.append(
                {
                    "protocol": protocol,
                    "model": model_name,
                    "fold": fold_idx,
                    "n_train_original": int(len(train_idx)),
                    "n_validation_original": int(len(test_idx)),
                    "n_virtual": int(augment),
                    **metric_values,
                }
            )

    fold_metrics = pd.DataFrame(rows)
    summary = summarize_metric_frame(fold_metrics)
    return FoldLocalRun(fold_metrics=fold_metrics, summary=summary)
