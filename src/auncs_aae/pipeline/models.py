from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def build_classifier(name: str, random_state: int = 42):
    """Build classifiers used in the manuscript comparison."""

    normalized = name.replace(" ", "").replace("_", "").lower()
    if normalized in {"logistic", "logisticregression"}:
        return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)
    if normalized in {"svc", "svm"}:
        return SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=random_state)
    if normalized in {"rf", "randomforest"}:
        return RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
        )
    if normalized in {"decisiontree", "decisiontreeclassifier"}:
        return DecisionTreeClassifier(max_depth=4, min_samples_leaf=2, class_weight="balanced", random_state=random_state)
    if normalized in {"knn", "kneighbors"}:
        return KNeighborsClassifier(n_neighbors=5, weights="distance")
    if normalized in {"gbe", "gradientboosting"}:
        return GradientBoostingClassifier(random_state=random_state)
    if normalized in {"mlp", "neuralnetwork"}:
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-3,
            learning_rate_init=1e-3,
            max_iter=100,
            early_stopping=False,
            random_state=random_state,
        )
    if normalized in {"xgboost", "xgb"}:
        try:
            from xgboost import XGBClassifier

            return XGBClassifier(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=random_state,
            )
        except Exception:
            return GradientBoostingClassifier(random_state=random_state)
    raise ValueError(f"Unknown classifier: {name}")
