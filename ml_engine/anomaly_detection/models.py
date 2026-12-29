"""Unified anomaly detector wrappers with convention: higher score = more anomalous.

NOTE: Scores emitted by these detectors are UNCALIBRATED anomaly scores, NOT probabilities.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM


class BaseAnomalyDetector(ABC):
    """Common interface for all SECUENCE unsupervised anomaly detectors."""

    model_name: str

    @abstractmethod
    def fit(self, X_train: np.ndarray) -> "BaseAnomalyDetector":
        """Fit strictly on unlabelled / benign training feature matrix."""

    @abstractmethod
    def score(self, X: np.ndarray) -> np.ndarray:
        """Return 1-D float64 array where higher values indicate greater anomaly."""

    @abstractmethod
    def get_params(self) -> dict[str, object]:
        """Return serialisable hyperparameters."""


@dataclass
class RobustZScoreBaseline(BaseAnomalyDetector):
    """Interpretable statistical baseline using per-feature median & MAD (clipped L2/mean).

    Serves as a transparent floor: any ML detector must justify its complexity
    against this simple distance-from-median baseline.
    """

    clip_z: float = 20.0
    aggregation: str = "rms"  # "rms" | "mean" | "max"
    eps: float = 1e-6
    model_name: str = field(init=False, default="robust_zscore_baseline")
    median_: np.ndarray | None = field(init=False, default=None)
    scale_: np.ndarray | None = field(init=False, default=None)

    def fit(self, X_train: np.ndarray) -> "RobustZScoreBaseline":
        X = np.asarray(X_train, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X_train must be a non-empty 2-D array.")
        med = np.median(X, axis=0)
        mad = np.median(np.abs(X - med), axis=0)
        # Convert MAD to Gaussian-consistent std estimate; fall back to std/1.0 for flat features.
        scale = 1.4826 * mad
        std_fallback = np.std(X, axis=0)
        scale = np.where(scale > self.eps, scale, np.where(std_fallback > self.eps, std_fallback, 1.0))
        self.median_ = med
        self.scale_ = scale
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.median_ is None or self.scale_ is None:
            raise RuntimeError("RobustZScoreBaseline must be fitted before scoring.")
        arr = np.asarray(X, dtype=np.float64)
        z = np.clip(np.abs((arr - self.median_) / self.scale_), 0.0, self.clip_z)
        if self.aggregation == "rms":
            return np.sqrt(np.mean(z * z, axis=1))
        if self.aggregation == "mean":
            return np.mean(z, axis=1)
        if self.aggregation == "max":
            return np.max(z, axis=1)
        raise ValueError(f"Unsupported aggregation: {self.aggregation}")

    def get_params(self) -> dict[str, object]:
        return {"clip_z": self.clip_z, "aggregation": self.aggregation, "eps": self.eps}


class IsolationForestDetector(BaseAnomalyDetector):
    """Wrapper around sklearn IsolationForest (higher = more anomalous)."""

    model_name = "isolation_forest"

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        max_samples: int | float | str = 256,
        contamination: str | float = "auto",
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.params = {
            "n_estimators": n_estimators,
            "max_samples": max_samples,
            "contamination": contamination,
            "random_state": random_state,
            "n_jobs": n_jobs,
        }
        self._model = IsolationForest(**self.params)

    def fit(self, X_train: np.ndarray) -> "IsolationForestDetector":
        self._model.fit(X_train)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        # sklearn score_samples returns negative path-based normality; negate so higher = anomalous.
        return -np.asarray(self._model.score_samples(X), dtype=np.float64)

    def get_params(self) -> dict[str, object]:
        return dict(self.params)


class LOFDetector(BaseAnomalyDetector):
    """Wrapper around sklearn LocalOutlierFactor in novelty=True mode."""

    model_name = "local_outlier_factor"

    def __init__(
        self,
        *,
        n_neighbors: int = 35,
        metric: str = "minkowski",
        p: int = 2,
        clip_value: float | None = 50.0,
        n_jobs: int = -1,
    ) -> None:
        self.clip_value = clip_value
        self.params = {
            "n_neighbors": n_neighbors,
            "novelty": True,
            "metric": metric,
            "p": p,
            "n_jobs": n_jobs,
        }
        self._model = LocalOutlierFactor(**self.params)

    def _prepare(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if self.clip_value is not None:
            arr = np.clip(arr, -self.clip_value, self.clip_value)
        return arr

    def fit(self, X_train: np.ndarray) -> "LOFDetector":
        self._model.fit(self._prepare(X_train))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -np.asarray(self._model.score_samples(self._prepare(X)), dtype=np.float64)

    def get_params(self) -> dict[str, object]:
        return {**self.params, "clip_value": self.clip_value}


class OneClassSVMDetector(BaseAnomalyDetector):
    """Wrapper around sklearn OneClassSVM (RBF boundary around normal traffic)."""

    model_name = "one_class_svm"

    def __init__(
        self,
        *,
        kernel: str = "rbf",
        nu: float = 0.01,
        gamma: str | float = "scale",
        clip_value: float | None = 50.0,
    ) -> None:
        self.clip_value = clip_value
        self.params = {"kernel": kernel, "nu": nu, "gamma": gamma}
        self._model = OneClassSVM(**self.params)

    def _prepare(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if self.clip_value is not None:
            arr = np.clip(arr, -self.clip_value, self.clip_value)
        return arr

    def fit(self, X_train: np.ndarray) -> "OneClassSVMDetector":
        self._model.fit(self._prepare(X_train))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        # Positive decision_function means inside boundary (normal); negate so higher = anomalous.
        return -np.asarray(self._model.decision_function(self._prepare(X)), dtype=np.float64)

    def get_params(self) -> dict[str, object]:
        return {**self.params, "clip_value": self.clip_value}
