"""Versioned artifact persistence and metadata sidecar management."""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from ml_engine.anomaly_detection.models import BaseAnomalyDetector
from ml_engine.feature_engineering.flow_features import LeakSafePreprocessor


def save_anomaly_artifact(
    artifact_dir: Path,
    *,
    detector: BaseAnomalyDetector,
    preprocessor: LeakSafePreprocessor,
    metadata: dict[str, object],
) -> Path:
    """Persist fitted detector, fitted preprocessor, and explicit metadata JSON."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, artifact_dir / "detector.joblib")
    joblib.dump(preprocessor, artifact_dir / "preprocessor.joblib")

    full_meta = {
        **metadata,
        "model_name": detector.model_name,
        "hyperparameters": detector.get_params(),
        "feature_columns": list(preprocessor.feature_columns),
        "feature_count": len(preprocessor.feature_columns),
        "scaler_type": preprocessor.scaler_type,
        "score_direction": "higher_is_more_anomalous",
        "is_calibrated": False,
        "calibration_note": (
            "Raw anomaly scores are NOT calibrated probabilities and must not be "
            "displayed or interpreted as attack likelihood percentages."
        ),
    }
    meta_path = artifact_dir / "metadata.json"
    meta_path.write_text(json.dumps(full_meta, indent=2) + "\n", encoding="utf-8")
    return artifact_dir


def load_anomaly_artifact(
    artifact_dir: Path,
) -> tuple[BaseAnomalyDetector, LeakSafePreprocessor, dict[str, object]]:
    """Load a locally generated, versioned anomaly artifact bundle."""
    required = ("detector.joblib", "preprocessor.joblib", "metadata.json")
    missing = [name for name in required if not (artifact_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete anomaly artifact at {artifact_dir}; missing: {missing}"
        )

    metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    detector = joblib.load(artifact_dir / "detector.joblib")
    preprocessor = joblib.load(artifact_dir / "preprocessor.joblib")
    return detector, preprocessor, metadata
