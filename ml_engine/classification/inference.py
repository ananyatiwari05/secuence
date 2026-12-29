"""Decoupled online inference service for versioned supervised classifiers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.classification.artifacts import load_classifier_artifact


class ClassifierInferenceService:
    """Validates incoming telemetry rows and emits structured threat classifications."""

    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.model, self.preprocessor, self.metadata = load_classifier_artifact(self.artifact_dir)
        self.expected_columns: list[str] = list(self.metadata["feature_columns"])
        self.classes: list[str] = list(self.metadata["classes"])
        self.model_version: str = str(self.metadata.get("model_version", "unknown"))
        self.model_name: str = str(self.metadata.get("model_name", "unknown"))

    def validate_input(self, df: pd.DataFrame) -> pd.DataFrame:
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
                if coerced.isna().all() and ordered[col].notna().any():
                    raise ValueError(f"Invalid input dtype for numeric feature '{col}'.")
                ordered[col] = coerced
        return ordered

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        ordered = self.validate_input(df)
        X = self.preprocessor.transform(ordered).to_numpy(dtype=np.float64)
        probas = np.asarray(self.model.predict_proba(X), dtype=np.float64)
        pred_ids = np.argmax(probas, axis=1)
        pred_labels = [self.classes[int(i)] for i in pred_ids]
        top_scores = np.max(probas, axis=1)

        out = pd.DataFrame(
            {
                "predicted_class": pred_labels,
                "top_model_score": top_scores,
                "is_malicious_pred": [lbl != "BENIGN" for lbl in pred_labels],
                "is_probability_calibrated": False,
                "model_name": self.model_name,
                "model_version": self.model_version,
            },
            index=df.index,
        )
        if "event_id" in df.columns:
            out.insert(0, "event_id", df["event_id"].astype(str))
        return out
