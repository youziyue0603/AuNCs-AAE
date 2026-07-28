from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_importance_frame(model, x, y, feature_names, random_state: int = 42) -> pd.DataFrame:
    result = permutation_importance(model, x, y, n_repeats=50, random_state=random_state, scoring="f1")
    frame = pd.DataFrame(
        {
            "feature": list(feature_names),
            "importance_mean": result.importances_mean,
            "importance_SD": result.importances_std,
        }
    )
    return frame.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def normalize_importance(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    total = np.sum(np.abs(arr))
    if total == 0:
        return np.zeros_like(arr)
    return np.abs(arr) / total
