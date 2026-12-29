"""Classification evaluation helpers (per-class P/R/F1, confusion matrix, ROC-AUC)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def evaluate_multiclass_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    *,
    class_names: list[str],
    benign_class_id: int = 0,
) -> dict[str, object]:
    """Compute rigorous multi-class + binary (BENIGN vs ATTACK) metrics."""
    labels_idx = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    per_class: dict[str, dict[str, float | int]] = {}
    for name in class_names:
        entry = report[name]
        per_class[name] = {
            "precision": round(float(entry["precision"]), 6),
            "recall": round(float(entry["recall"]), 6),
            "f1": round(float(entry["f1-score"]), 6),
            "support": int(entry["support"]),
        }

    # Binary BENIGN (0) vs ATTACK (1) evaluation derived from multi-class probabilities.
    y_true_bin = (y_true != benign_class_id).astype(np.int8)
    attack_score = 1.0 - np.asarray(y_proba[:, benign_class_id], dtype=np.float64)
    y_pred_bin = (y_pred != benign_class_id).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    binary_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    binary_recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    binary_precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    binary_f1 = (
        float(2 * binary_precision * binary_recall / (binary_precision + binary_recall))
        if (binary_precision + binary_recall) > 0
        else 0.0
    )

    binary_roc_auc: float | None = None
    binary_pr_auc: float | None = None
    if len(np.unique(y_true_bin)) == 2:
        binary_roc_auc = float(roc_auc_score(y_true_bin, attack_score))
        binary_pr_auc = float(average_precision_score(y_true_bin, attack_score))

    # Macro OvR ROC-AUC only across classes actually present in y_true.
    macro_ovr_auc: float | None = None
    present_classes = set(np.unique(y_true).tolist())
    if len(present_classes) == len(class_names):
        macro_ovr_auc = float(
            roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=labels_idx)
        )

    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "macro_ovr_roc_auc": round(macro_ovr_auc, 6) if macro_ovr_auc is not None else None,
        "binary_attack_vs_benign": {
            "precision": round(binary_precision, 6),
            "recall": round(binary_recall, 6),
            "f1": round(binary_f1, 6),
            "fpr": round(binary_fpr, 6),
            "roc_auc": round(binary_roc_auc, 6) if binary_roc_auc is not None else None,
            "pr_auc": round(binary_pr_auc, 6) if binary_pr_auc is not None else None,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "per_class": per_class,
        "confusion_matrix": {
            "classes": class_names,
            "matrix": cm.tolist(),
        },
    }
