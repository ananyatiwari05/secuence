"""TreeExplainer SHAP helper returning JSON-serialisable global & local explanations."""

from __future__ import annotations

import numpy as np
import shap

NON_CAUSALITY_NOTE = (
    "SHAP values quantify feature contribution to THIS model's prediction relative to "
    "a reference background. Attribution reflects learned statistical association — NOT causality."
)


def _normalize_shap_array(raw_values, num_samples: int, num_features: int) -> np.ndarray:
    """Standardise SHAP output across shap versions into shape (samples, features, classes)."""
    if isinstance(raw_values, list):
        # Older SHAP returns list[class] of (samples, features)
        return np.stack([np.asarray(v, dtype=np.float64) for v in raw_values], axis=-1)
    arr = np.asarray(raw_values, dtype=np.float64)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim == 3 and arr.shape[0] == num_samples and arr.shape[1] == num_features:
        return arr
    raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")


def compute_tree_shap_summary(
    model: object,
    X_explain: np.ndarray,
    feature_names: list[str],
    class_names: list[str],
    *,
    predicted_class_ids: np.ndarray | None = None,
    top_k_global: int = 15,
    max_local_examples: int = 5,
    top_k_local: int = 8,
    event_ids: list[str] | None = None,
) -> dict[str, object]:
    """Compute global mean |SHAP| ranking and concrete local prediction explanations."""
    X = np.asarray(X_explain, dtype=np.float64)
    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(X)
    shap_arr = _normalize_shap_array(raw, X.shape[0], X.shape[1])

    # Global importance: mean absolute attribution averaged across samples and classes.
    global_abs = np.mean(np.abs(shap_arr), axis=(0, 2))
    order = np.argsort(global_abs)[::-1][:top_k_global]
    global_top = [
        {
            "feature": feature_names[int(idx)],
            "mean_abs_shap": round(float(global_abs[int(idx)]), 6),
        }
        for idx in order
    ]

    # Per-class global importance (top 5 per class).
    per_class_top: dict[str, list[dict[str, object]]] = {}
    for c_idx, c_name in enumerate(class_names):
        if c_idx >= shap_arr.shape[2]:
            break
        cls_abs = np.mean(np.abs(shap_arr[:, :, c_idx]), axis=0)
        c_order = np.argsort(cls_abs)[::-1][:5]
        per_class_top[c_name] = [
            {
                "feature": feature_names[int(idx)],
                "mean_abs_shap": round(float(cls_abs[int(idx)]), 6),
            }
            for idx in c_order
        ]

    # Concrete local explanations for up to max_local_examples rows.
    local_examples: list[dict[str, object]] = []
    if predicted_class_ids is None:
        pred_ids = np.argmax(model.predict_proba(X), axis=1)
    else:
        pred_ids = np.asarray(predicted_class_ids, dtype=np.int64)

    for row_i in range(min(max_local_examples, X.shape[0])):
        c_id = int(pred_ids[row_i])
        c_slice = shap_arr[row_i, :, min(c_id, shap_arr.shape[2] - 1)]
        top_local_idx = np.argsort(np.abs(c_slice))[::-1][:top_k_local]
        contributions = [
            {
                "feature": feature_names[int(j)],
                "shap_value": round(float(c_slice[int(j)]), 6),
                "direction": "pushes_toward_class" if c_slice[int(j)] >= 0 else "pushes_away_from_class",
            }
            for j in top_local_idx
        ]
        example: dict[str, object] = {
            "sample_index": row_i,
            "predicted_class": class_names[c_id],
            "top_contributions": contributions,
        }
        if event_ids is not None and row_i < len(event_ids):
            example["event_id"] = str(event_ids[row_i])
        local_examples.append(example)

    return {
        "explainer": "shap.TreeExplainer",
        "samples_explained": int(X.shape[0]),
        "attribution_is_causal": False,
        "non_causality_note": NON_CAUSALITY_NOTE,
        "global_top_features": global_top,
        "per_class_top_features": per_class_top,
        "local_examples": local_examples,
    }
