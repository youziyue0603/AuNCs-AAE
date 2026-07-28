from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass
class AAEConfig:
    """Approximate Attribution Enhancement settings used in the revised paper."""

    alpha: float = 1.0
    beta: float = 0.6
    membership_threshold: float = 0.98
    covariance_floor: float = 1e-6
    random_state: int = 42
    max_candidate_multiplier: int = 8


class FoldLocalAAEGenerator:
    """Training-fold-only virtual sample generator.

    The generator estimates a diagonal local variance matrix ``D`` from the
    training fold, uses ``D^{-1}`` as the precision in the Mahalanobis-like
    membership score, and accepts only high-membership candidates. Held-out
    records are never used by ``fit`` or ``sample``.
    """

    def __init__(self, config: AAEConfig | None = None):
        self.config = config or AAEConfig()
        self.center_: np.ndarray | None = None
        self.variance_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None
        self.feature_min_: np.ndarray | None = None
        self.feature_max_: np.ndarray | None = None
        self.train_x_: np.ndarray | None = None
        self.train_y_: np.ndarray | None = None

    def fit(self, x_train, y_train=None) -> "FoldLocalAAEGenerator":
        x = np.asarray(x_train, dtype=float)
        if x.ndim != 2:
            raise ValueError("x_train must be a 2D matrix.")
        self.train_x_ = x.copy()
        self.train_y_ = None if y_train is None else np.asarray(y_train, dtype=int).copy()
        self.center_ = x.mean(axis=0)
        variance = x.var(axis=0, ddof=1)
        variance = np.maximum(variance, self.config.covariance_floor)
        self.variance_ = variance
        self.precision_ = 1.0 / variance
        self.feature_min_ = x.min(axis=0)
        self.feature_max_ = x.max(axis=0)
        return self

    def _check_fitted(self) -> None:
        if self.center_ is None or self.variance_ is None or self.precision_ is None or self.train_x_ is None:
            raise RuntimeError("AAE generator is not fitted.")

    def membership(self, x) -> np.ndarray:
        self._check_fitted()
        x_arr = np.asarray(x, dtype=float)
        diff = x_arr - self.center_
        sq_mahal = np.sum(diff * diff * self.precision_, axis=1)
        return np.exp(-0.5 * sq_mahal / x_arr.shape[1])

    def sample(self, n_virtual: int) -> tuple[np.ndarray, np.ndarray]:
        """Return accepted virtual samples and their membership scores."""

        self._check_fitted()
        if n_virtual <= 0:
            return np.empty((0, self.train_x_.shape[1])), np.empty((0,))

        rng = np.random.default_rng(self.config.random_state)
        accepted: list[np.ndarray] = []
        scores: list[np.ndarray] = []
        batch_size = max(512, min(10000, n_virtual))
        attempts = 0
        max_attempts = max(1, self.config.max_candidate_multiplier * n_virtual)
        noise_scale = self.config.beta * np.sqrt(self.variance_) * self.config.alpha

        while sum(len(chunk) for chunk in accepted) < n_virtual and attempts < max_attempts:
            anchors = self.train_x_[rng.integers(0, self.train_x_.shape[0], size=batch_size)]
            candidates = anchors + rng.normal(loc=0.0, scale=noise_scale, size=anchors.shape)
            candidates = np.clip(candidates, self.feature_min_, self.feature_max_)
            membership = self.membership(candidates)
            keep = membership >= self.config.membership_threshold
            if np.any(keep):
                accepted.append(candidates[keep])
                scores.append(membership[keep])
            attempts += batch_size

        if not accepted:
            raise RuntimeError(
                "No virtual samples were accepted. Lower membership_threshold or increase max_candidate_multiplier."
            )

        x_virtual = np.vstack(accepted)[:n_virtual]
        membership_virtual = np.concatenate(scores)[:n_virtual]
        return x_virtual, membership_virtual

    def pseudo_labels(self, x_virtual) -> np.ndarray:
        """Assign virtual samples by nearest original training record."""

        self._check_fitted()
        if self.train_y_ is None:
            raise RuntimeError("y_train is required for pseudo-label assignment.")
        nn = NearestNeighbors(n_neighbors=1)
        nn.fit(self.train_x_)
        nearest = nn.kneighbors(np.asarray(x_virtual, dtype=float), return_distance=False).ravel()
        return self.train_y_[nearest]

    def augment(self, n_virtual: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_virtual, membership = self.sample(n_virtual)
        y_virtual = self.pseudo_labels(x_virtual)
        return x_virtual, y_virtual, membership
