"""Versioned classifier artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from ml_engine.feature_engineering.flow_features import LeakSafePreprocessor


def save_classifier_artifact(
    artifact_dir: Path,
    *,
    model: object,
    preprocessor: LeakSafePreprocessor,
    metadata: dict[str, object],
) -> Path:
    """Persist fitted classifier, fitted preprocessor, and metadata JSON."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact_dir / "model.joblib")
    joblib.dump(preprocessor, artifact_dir / "preprocessor.joblib")

    full_meta = {
        **metadata,
        "feature_columns": list(preprocessor.feature_columns),
        "feature_count": len(preprocessor.feature_columns),
        "scaler_type": preprocessor.scaler_type,
        "is_probability_calibrated": False,
        "calibration_note": (
            "Raw classifier scores / softmax outputs are uncalibrated model confidences; "
            "do not treat them as guaranteed real-world attack probabilities."
        ),
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(full_meta, indent=2) + "\n", encoding="utf-8")
    return artifact_dir


def load_classifier_artifact(
    artifact_dir: Path,
) -> tuple[object, LeakSafePreprocessor, dict[str, object]]:
    """Load a locally produced versioned classifier bundle."""
    required = ("model.joblib", "preprocessor.joblib", "metadata.json")
    missing = [f for f in required if not (artifact_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete classifier artifact at {artifact_dir}; missing {missing}")
    metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(artifact_dir / "model.joblib")
    preprocessor = joblib.load(artifact_dir / "preprocessor.joblib")
    return model, preprocessor, metadata
