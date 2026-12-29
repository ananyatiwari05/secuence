"""Unit & contract tests for Phase 2 anomaly detection, thresholding, artifacts, and inference."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.anomaly_detection.artifacts import save_anomaly_artifact
from ml_engine.anomaly_detection.inference import AnomalyInferenceService
from ml_engine.anomaly_detection.models import (
    IsolationForestDetector,
    LOFDetector,
    OneClassSVMDetector,
    RobustZScoreBaseline,
)
from ml_engine.anomaly_detection.thresholds import (
    compute_operating_points,
    evaluate_anomaly_predictions,
    select_threshold_on_val,
)
from ml_engine.feature_engineering.flow_features import LeakSafePreprocessor


def _make_synthetic_frames(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_norm = 120
    train_df = pd.DataFrame(
        {
            "event_id": [f"tr:{i}" for i in range(n_norm)],
            "f1": rng.normal(0.0, 1.0, n_norm),
            "f2": rng.normal(10.0, 2.0, n_norm),
            "f3": rng.normal(-3.0, 0.5, n_norm),
            "label": "BENIGN",
            "is_malicious": 0,
        }
    )
    val_norm = pd.DataFrame(
        {
            "event_id": [f"vn:{i}" for i in range(40)],
            "f1": rng.normal(0.0, 1.0, 40),
            "f2": rng.normal(10.0, 2.0, 40),
            "f3": rng.normal(-3.0, 0.5, 40),
            "label": "BENIGN",
            "is_malicious": 0,
        }
    )
    val_anom = pd.DataFrame(
        {
            "event_id": [f"va:{i}" for i in range(20)],
            "f1": rng.normal(12.0, 1.0, 20),
            "f2": rng.normal(40.0, 2.0, 20),
            "f3": rng.normal(10.0, 0.5, 20),
            "label": "DDoS",
            "is_malicious": 1,
        }
    )
    return train_df, pd.concat([val_norm, val_anom], ignore_index=True)


class TestPhase2Anomaly(unittest.TestCase):
    def test_all_detectors_rank_outliers_higher(self) -> None:
        train_df, val_df = _make_synthetic_frames()
        prep = LeakSafePreprocessor(scaler_type="robust").fit_on_train(train_df)
        X_tr = prep.transform(train_df).to_numpy(dtype=np.float64)
        X_va = prep.transform(val_df).to_numpy(dtype=np.float64)
        y_va = val_df["is_malicious"].to_numpy(dtype=np.int8)

        detectors = [
            RobustZScoreBaseline(clip_z=20.0),
            IsolationForestDetector(n_estimators=50, random_state=42, n_jobs=1),
            LOFDetector(n_neighbors=15, clip_value=50.0, n_jobs=1),
            OneClassSVMDetector(nu=0.05, clip_value=50.0),
        ]
        for det in detectors:
            det.fit(X_tr)
            scores = det.score(X_va)
            self.assertEqual(scores.shape, (len(val_df),))
            self.assertGreater(scores[y_va == 1].mean(), scores[y_va == 0].mean())

    def test_thresholding_and_block_delay(self) -> None:
        scores = np.array([0.1, 0.2, 0.3, 0.9, 1.5, 0.2, 0.1, 2.0])
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        labels = np.array(["BENIGN", "BENIGN", "BENIGN", "BENIGN", "DDoS", "DDoS", "DDoS", "DDoS"])
        blocks = np.array(["b0", "b0", "b0", "b0", "b1", "b1", "b1", "b1"])
        order = np.arange(len(scores))

        ops = compute_operating_points(scores, y_true)
        self.assertIn("best_f1", ops)
        self.assertIn("target_fpr_0.01", ops)
        self.assertIn("target_fpr_0.05", ops)

        sel = select_threshold_on_val(scores, y_true, strategy="best_f1")
        ev = evaluate_anomaly_predictions(
            scores, y_true, float(sel["threshold"]), labels=labels, block_ids=blocks, row_indices=order
        )
        self.assertIn("per_label_flag_rate", ev)
        self.assertIn("block_level_evaluation", ev)
        self.assertEqual(ev["block_level_evaluation"]["malicious_blocks"], 1)
        self.assertEqual(ev["block_level_evaluation"]["detected_blocks"], 1)

    def test_artifact_save_load_and_inference_guards(self) -> None:
        train_df, val_df = _make_synthetic_frames()
        prep = LeakSafePreprocessor(scaler_type="robust").fit_on_train(train_df)
        X_tr = prep.transform(train_df).to_numpy(dtype=np.float64)
        det = RobustZScoreBaseline().fit(X_tr)

        with tempfile.TemporaryDirectory() as tmp:
            art_dir = Path(tmp) / "rz"
            save_anomaly_artifact(
                art_dir,
                detector=det,
                preprocessor=prep,
                metadata={"model_version": "test-v1", "threshold": 3.0},
            )
            meta = json.loads((art_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertFalse(meta["is_calibrated"])
            self.assertEqual(meta["score_direction"], "higher_is_more_anomalous")

            svc = AnomalyInferenceService(art_dir)
            # Reordered columns + extra column should still score cleanly.
            reordered = val_df[["f3", "event_id", "f1", "f2"]].copy()
            reordered["extra_col"] = "ignored"
            scored = svc.score_dataframe(reordered)
            self.assertEqual(len(scored), len(val_df))
            self.assertFalse(bool(scored["is_calibrated"].any()))
            self.assertIn("event_id", scored.columns)

            # Missing required column must fail loudly.
            with self.assertRaises(ValueError):
                svc.score_dataframe(val_df.drop(columns=["f2"]))

            # Completely non-numeric string column must fail loudly.
            bad_dtype = val_df.copy()
            bad_dtype["f1"] = "not_a_number"
            with self.assertRaises(ValueError):
                svc.score_dataframe(bad_dtype)

            # Empty input must fail loudly.
            with self.assertRaises(ValueError):
                svc.score_dataframe(val_df.iloc[0:0])

            # Inf / NaN values must not crash inference (replaced safely by preprocessor).
            with_inf = val_df.iloc[:3].copy()
            with_inf.loc[0, "f1"] = np.inf
            with_inf.loc[1, "f2"] = np.nan
            out_inf = svc.score_dataframe(with_inf)
            self.assertFalse(np.isnan(out_inf["anomaly_score"].to_numpy()).any())


if __name__ == "__main__":
    unittest.main()
