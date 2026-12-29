"""Supervised threat classifier definitions & class-weight helpers."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight


def compute_train_sample_weights(y_train: np.ndarray, *, mode: str = "balanced") -> np.ndarray | None:
    """Compute sample weights strictly from training labels (never val/test!)."""
    if mode == "none":
        return None
    if mode == "balanced":
        return compute_sample_weight(class_weight="balanced", y=y_train)
    raise ValueError(f"Unsupported weight mode: {mode}")


def build_classifier(name: str, *, num_classes: int, seed: int = 42, class_weighted: bool = True):
    """Instantiate a reproducible baseline or ensemble threat classifier."""
    cw = "balanced" if class_weighted else None

    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=500,
            C=1.0,
            class_weight=cw,
            random_state=seed,
        )
    if name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=14,
            min_samples_leaf=5,
            class_weight=cw,
            random_state=seed,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=18,
            min_samples_leaf=2,
            class_weight=cw,
            random_state=seed,
            n_jobs=-1,
        )
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=num_classes,
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown classifier name: {name}")
