"""Unit & contract tests for Phase 3 supervised classification, taxonomy, artifacts & SHAP."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.classification.artifacts import save_classifier_artifact
from ml_engine.classification.inference import ClassifierInferenceService
from ml_engine.classification.models import build_classifier, compute_train_sample_weights
from ml_engine.classification.taxonomy import FAMILY_CLASSES, map_labels_to_families
from ml_engine.evaluation import evaluate_multiclass_predictions
from ml_engine.explainability.shap_explainer import compute_tree_shap_summary
from ml_engine.feature_engineering.flow_features import LeakSafePreprocessor


def _make_multiclass_df(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    specs = [("BENIGN", 0.0, 40), ("DoS", 5.0, 20), ("PortScan", -5.0, 20)]
    idx = 0
    for fam, center, count in specs:
        for _ in range(count):
            rows.append(
                {
                    "event_id": f"ev:{idx}",
                    "f1": float(rng.normal(center, 0.8)),
                    "f2": float(rng.normal(center * 0.5, 1.0)),
                    "f3": float(rng.normal(0.0, 1.0)),
                    "attack_family": fam,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


class TestPhase3Classifier(unittest.TestCase):
    def test_taxonomy_mapping_tracks_ultra_rare(self) -> None:
        raw = pd.Series(["BENIGN", "DoS Hulk", "FTP-Patator", "Web Attack - XSS", "Heartbleed", "Infiltration"])
        mapped, excluded = map_labels_to_families(raw)
        self.assertEqual(mapped.iloc[0], "BENIGN")
        self.assertEqual(mapped.iloc[1], "DoS")
        self.assertEqual(mapped.iloc[2], "BruteForce")
        self.assertEqual(mapped.iloc[3], "WebAttack")
        self.assertTrue(pd.isna(mapped.iloc[4]))
        self.assertEqual(excluded, {"Heartbleed": 1, "Infiltration": 1})

    def test_sample_weights_and_xgboost_shap_and_inference(self) -> None:
        df = _make_multiclass_df()
        label_map = {"BENIGN": 0, "DoS": 1, "PortScan": 2}
        classes = ["BENIGN", "DoS", "PortScan"]
        y = df["attack_family"].map(label_map).to_numpy(dtype=np.int64)

        weights = compute_train_sample_weights(y, mode="balanced")
        self.assertIsNotNone(weights)
        # Minority classes must get larger weights than BENIGN.
        self.assertGreater(weights[y == 1][0], weights[y == 0][0])

        prep = LeakSafePreprocessor(scaler_type="none").fit_on_train(df)
        X = prep.transform(df).to_numpy(dtype=np.float64)

        clf = build_classifier("xgboost", num_classes=3, seed=42, class_weighted=True)
        clf.fit(X, y, sample_weight=weights)
        proba = clf.predict_proba(X)
        pred = np.argmax(proba, axis=1)

        metrics = evaluate_multiclass_predictions(y, pred, proba, class_names=classes)
        self.assertGreater(metrics["macro_f1"], 0.9)
        self.assertIn("binary_attack_vs_benign", metrics)
        self.assertEqual(len(metrics["confusion_matrix"]["matrix"]), 3)

        shap_summary = compute_tree_shap_summary(
            clf,
            X[:12],
            feature_names=prep.feature_columns,
            class_names=classes,
            top_k_global=3,
            max_local_examples=2,
            event_ids=df["event_id"].iloc[:12].tolist(),
        )
        self.assertFalse(shap_summary["attribution_is_causal"])
        self.assertEqual(len(shap_summary["global_top_features"]), 3)
        self.assertEqual(len(shap_summary["local_examples"]), 2)

        with tempfile.TemporaryDirectory() as tmp:
            art_dir = Path(tmp) / "xgb"
            save_classifier_artifact(
                art_dir,
                model=clf,
                preprocessor=prep,
                metadata={"model_name": "xgboost_test", "model_version": "v-test", "classes": classes},
            )
            meta = json.loads((art_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertFalse(meta["is_probability_calibrated"])

            svc = ClassifierInferenceService(art_dir)
            preds = svc.predict_dataframe(df[["f3", "event_id", "f1", "f2"]])
            self.assertEqual(len(preds), len(df))
            self.assertFalse(bool(preds["is_probability_calibrated"].any()))
            with self.assertRaises(ValueError):
                svc.predict_dataframe(df.drop(columns=["f1"]))

    def test_family_classes_constant(self) -> None:
        self.assertEqual(len(FAMILY_CLASSES), 7)
        self.assertEqual(FAMILY_CLASSES[0], "BENIGN")


if __name__ == "__main__":
    unittest.main()
