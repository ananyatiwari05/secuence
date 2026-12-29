"""Decoupled online inference service for versioned anomaly detection artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.anomaly_detection.artifacts import load_anomaly_artifact


class AnomalyInferenceService:
    """Loads a frozen anomaly artifact and scores incoming feature records safely."""

    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.detector, self.preprocessor, self.metadata = load_anomaly_artifact(self.artifact_dir)
        self.expected_columns: list[str] = list(self.metadata["feature_columns"])
        self.threshold: float = float(self.metadata["threshold"])
        self.model_version: str = str(self.metadata.get("model_version", "unknown"))

    def validate_input(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate schema compatibility and coerce expected features to numeric."""
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("Input must be a non-empty pandas DataFrame.")

        missing = [c for c in self.expected_columns if c not in df.columns]
        if missing:
            raise ValueError(
                f"Schema mismatch: missing {len(missing)} required feature column(s), "
                f"starting with {missing[:5]}."
            )

        ordered = df[self.expected_columns].copy()
        for col in self.expected_columns:
            if not pd.api.types.is_numeric_dtype(ordered[col]):
                coerced = pd.to_numeric(ordered[col], errors="coerce")
                # Reject columns that are completely non-numeric when input wasn't null.
                if coerced.isna().all() and ordered[col].notna().any():
                    raise ValueError(f"Invalid input dtype for numeric feature '{col}'.")
                ordered[col] = coerced
        return ordered

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return uncalibrated anomaly scores and threshold flags per input row."""
        ordered = self.validate_input(df)
        transformed = self.preprocessor.transform(ordered)
        X = transformed.to_numpy(dtype=np.float64)
        scores = self.detector.score(X)
        flagged = scores >= self.threshold

        out = pd.DataFrame(
            {
                "anomaly_score": scores,
                "is_anomalous": flagged.astype(bool),
                "is_calibrated": False,
                "model_name": self.metadata["model_name"],
                "model_version": self.model_version,
                "threshold_used": self.threshold,
            },
            index=df.index,
        )
        if "event_id" in df.columns:
            out.insert(0, "event_id", df["event_id"].astype(str))
        return out
