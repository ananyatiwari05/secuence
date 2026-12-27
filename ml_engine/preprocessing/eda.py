"""Reproducible exploratory data analysis (EDA) summary generator."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.preprocessing.config import (
    BINARY_TARGET_COLUMN,
    PROVENANCE_COLUMNS,
    TARGET_COLUMN,
)
from ml_engine.preprocessing.schema import ValidationReport


def compute_eda_summary(
    df: pd.DataFrame,
    file_reports: list[ValidationReport] | None = None,
) -> dict[str, object]:
    """Compute honest, non-destructive EDA statistics for a loaded telemetry table."""
    excluded = set(PROVENANCE_COLUMNS) | {TARGET_COLUMN, BINARY_TARGET_COLUMN}
    feature_cols = [
        c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])
    ]

    constant_features: list[str] = []
    numeric_summary: dict[str, dict[str, float | int | None]] = {}

    for col in feature_cols:
        series = df[col].replace([np.inf, -np.inf], np.nan)
        valid = series.dropna()
        if valid.empty:
            constant_features.append(col)
            numeric_summary[col] = {
                "non_null": 0,
                "min": None,
                "p50": None,
                "p95": None,
                "max": None,
                "mean": None,
                "std": None,
            }
            continue
        if valid.nunique() <= 1:
            constant_features.append(col)
        numeric_summary[col] = {
            "non_null": int(len(valid)),
            "min": float(valid.min()),
            "p50": float(valid.quantile(0.50)),
            "p95": float(valid.quantile(0.95)),
            "max": float(valid.max()),
            "mean": float(valid.mean()),
            "std": float(valid.std(ddof=0)),
        }

    label_counts: dict[str, int] = {}
    label_proportions: dict[str, float] = {}
    if TARGET_COLUMN in df.columns and len(df) > 0:
        counts = df[TARGET_COLUMN].value_counts(dropna=False)
        label_counts = {str(k): int(v) for k, v in counts.items()}
        label_proportions = {
            str(k): round(float(v) / float(len(df)), 6) for k, v in counts.items()
        }

    capture_breakdown: dict[str, dict[str, int]] = {}
    if "capture_session" in df.columns and TARGET_COLUMN in df.columns:
        for session, grp in df.groupby("capture_session"):
            vc = grp[TARGET_COLUMN].value_counts()
            capture_breakdown[str(session)] = {str(k): int(v) for k, v in vc.items()}

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "numeric_feature_count": int(len(feature_cols)),
        "constant_or_empty_features": constant_features,
        "label_counts": label_counts,
        "label_proportions": label_proportions,
        "capture_session_breakdown": capture_breakdown,
        "file_validation_reports": [asdict(r) for r in (file_reports or [])],
        "numeric_summary": numeric_summary,
    }


def save_eda_summary(summary: dict[str, object], output_path: Path) -> Path:
    """Save EDA summary dictionary as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return output_path
