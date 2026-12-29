"""Validation-only threshold selection and event/block-level anomaly evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def select_threshold_on_val(
    scores: np.ndarray,
    y_true: np.ndarray,
    *,
    strategy: str = "target_fpr_0.05",
) -> dict[str, object]:
    """Select an anomaly decision threshold strictly from validation scores & labels.

    Strategies:
    - 'best_f1': maximises F1 across the validation PR curve.
    - 'target_fpr_0.01': percentile threshold on benign val flows yielding ~1% FPR.
    - 'target_fpr_0.05': percentile threshold on benign val flows yielding ~5% FPR.
    """
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int8)

    if strategy == "best_f1":
        precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
        if len(thresholds) == 0:
            chosen = float(np.quantile(scores, 0.99))
        else:
            f1s = 2 * precisions[:-1] * recalls[:-1] / np.clip(precisions[:-1] + recalls[:-1], 1e-12, None)
            best_idx = int(np.argmax(f1s))
            chosen = float(thresholds[best_idx])
    elif strategy.startswith("target_fpr_"):
        target_fpr = float(strategy.split("target_fpr_")[1])
        benign_scores = scores[y_true == 0]
        if benign_scores.size == 0:
            raise ValueError("Cannot compute target-FPR threshold without benign validation rows.")
        chosen = float(np.quantile(benign_scores, 1.0 - target_fpr))
    else:
        raise ValueError(f"Unsupported threshold strategy: {strategy}")

    return {"strategy": strategy, "threshold": chosen}


def compute_operating_points(scores: np.ndarray, y_true: np.ndarray) -> dict[str, dict[str, float]]:
    """Evaluate three transparent operating points (best_f1, FPR~1%, FPR~5%) on a split."""
    out: dict[str, dict[str, float]] = {}
    for strategy in ("best_f1", "target_fpr_0.01", "target_fpr_0.05"):
        sel = select_threshold_on_val(scores, y_true, strategy=strategy)
        thr = float(sel["threshold"])
        metrics = evaluate_anomaly_predictions(scores, y_true, thr)
        out[strategy] = {
            "threshold": thr,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "fpr": metrics["fpr"],
        }
    return out


def evaluate_anomaly_predictions(
    scores: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    *,
    labels: pd.Series | np.ndarray | None = None,
    block_ids: pd.Series | np.ndarray | None = None,
    row_indices: pd.Series | np.ndarray | None = None,
) -> dict[str, object]:
    """Compute anomaly metrics beyond accuracy, including per-attack recall & burst delay."""
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred = (scores >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    roc_auc: float | None = None
    pr_auc: float | None = None
    if len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, scores))
        pr_auc = float(average_precision_score(y_true, scores))

    result: dict[str, object] = {
        "threshold": float(threshold),
        "sample_count": int(len(y_true)),
        "benign_count": int((y_true == 0).sum()),
        "malicious_count": int((y_true == 1).sum()),
        "predicted_anomaly_count": int((y_pred == 1).sum()),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    if labels is not None:
        lbl_arr = np.asarray(labels, dtype=object)
        per_attack: dict[str, dict[str, float | int]] = {}
        for lbl in sorted(set(str(x) for x in lbl_arr)):
            mask = np.array([str(x) == lbl for x in lbl_arr])
            total = int(mask.sum())
            flagged = int(y_pred[mask].sum())
            rate = float(flagged / total) if total > 0 else 0.0
            per_attack[lbl] = {
                "count": total,
                "flagged": flagged,
                "flag_rate": round(rate, 6),
            }
        result["per_label_flag_rate"] = per_attack

    if block_ids is not None:
        frame = pd.DataFrame(
            {
                "block_id": np.asarray(block_ids, dtype=object),
                "y_true": y_true,
                "y_pred": y_pred,
                "order": (
                    np.asarray(row_indices, dtype=np.int64)
                    if row_indices is not None
                    else np.arange(len(y_true))
                ),
            }
        )
        malicious_blocks = 0
        detected_blocks = 0
        delays: list[int] = []
        benign_only_blocks = 0
        false_alarm_blocks = 0

        for _, grp in frame.groupby("block_id"):
            g = grp.sort_values("order").reset_index(drop=True)
            mal_positions = np.flatnonzero(g["y_true"].to_numpy() == 1)
            if mal_positions.size == 0:
                benign_only_blocks += 1
                if (g["y_pred"].to_numpy() == 1).any():
                    false_alarm_blocks += 1
                continue
            malicious_blocks += 1
            first_mal = int(mal_positions[0])
            flagged_after = np.flatnonzero(g["y_pred"].to_numpy()[mal_positions] == 1)
            if flagged_after.size > 0:
                detected_blocks += 1
                first_detected = int(mal_positions[flagged_after[0]])
                delays.append(first_detected - first_mal)

        result["block_level_evaluation"] = {
            "malicious_blocks": malicious_blocks,
            "detected_blocks": detected_blocks,
            "block_detection_rate": (
                round(float(detected_blocks / malicious_blocks), 6)
                if malicious_blocks > 0
                else None
            ),
            "median_detection_delay_rows": (
                float(np.median(delays)) if delays else None
            ),
            "mean_detection_delay_rows": (
                round(float(np.mean(delays)), 2) if delays else None
            ),
            "benign_only_blocks": benign_only_blocks,
            "false_alarm_benign_blocks": false_alarm_blocks,
        }

    return result
