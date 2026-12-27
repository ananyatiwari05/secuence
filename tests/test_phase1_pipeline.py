"""Unit tests for Phase 1 CIC-IDS2017 data pipeline using a synthetic fixture.

NOTE: tests/fixtures/synthetic_cicids_sample.csv is a tiny SYNTHETIC file used solely
to test code correctness. It is NEVER used for model training or reported EDA metrics.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.feature_engineering.flow_features import (
    LeakSafePreprocessor,
    add_derived_flow_features,
    select_feature_columns,
)
from ml_engine.preprocessing.cicids2017_loader import (
    load_single_csv,
    verify_dataset_directory,
)
from ml_engine.preprocessing.eda import compute_eda_summary
from ml_engine.preprocessing.schema import (
    clean_dataframe,
    normalize_columns,
    normalize_label,
)
from ml_engine.preprocessing.splits import (
    assert_zero_group_leakage,
    build_group_aware_split,
    save_split_manifest,
)

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "synthetic_cicids_sample.csv"


class TestPhase1Pipeline(unittest.TestCase):
    def test_normalize_columns_and_duplicates(self) -> None:
        raw = [" Destination Port", " Flow Bytes/s ", "Fwd Header Length", "Fwd Header Length"]
        cols, renamed = normalize_columns(raw)
        self.assertEqual(
            cols,
            ["destination_port", "flow_bytes_s", "fwd_header_length", "fwd_header_length_dup1"],
        )
        self.assertEqual(renamed, {"Fwd Header Length": "fwd_header_length_dup1"})

    def test_normalize_label_cleans_dash_and_benign(self) -> None:
        self.assertEqual(normalize_label(" benign "), "BENIGN")
        self.assertEqual(
            normalize_label("Web Attack \u2013 Brute Force"),
            "Web Attack - Brute Force",
        )
        self.assertEqual(
            normalize_label("Web Attack \ufffd Brute Force"),
            "Web Attack - Brute Force",
        )

    def test_load_single_csv_provenance_and_quality_report(self) -> None:
        bundle = load_single_csv(
            FIXTURE_CSV,
            capture_day="Synthetic",
            capture_session="synthetic_test",
            block_size=3,
        )
        self.assertTrue(bundle.report.is_valid)
        self.assertEqual(bundle.report.raw_row_count, 12)
        self.assertEqual(bundle.report.exact_duplicate_rows, 1)
        self.assertEqual(bundle.report.inf_count_total, 1)
        self.assertEqual(bundle.report.nan_count_total, 1)
        self.assertEqual(bundle.report.negative_flow_duration_rows, 1)
        # pandas.read_csv disambiguates duplicate CSV headers as '<name>.1', which
        # normalize_columns turns into 'fwd_header_length_1'.
        self.assertIn("fwd_header_length_1", bundle.df.columns)
        self.assertIn("Web Attack - Brute Force", bundle.report.label_counts)
        self.assertEqual(len(bundle.source_sha256), 64)
        self.assertEqual(bundle.df["temporal_block_id"].nunique(), 4)

    def test_clean_dataframe_drops_duplicates_and_replaces_inf(self) -> None:
        bundle = load_single_csv(
            FIXTURE_CSV,
            capture_day="Synthetic",
            capture_session="synthetic_test",
            block_size=3,
        )
        cleaned, stats = clean_dataframe(
            bundle.df,
            drop_exact_duplicates=True,
            replace_inf_with_nan=True,
            clip_negative_flow_duration=True,
        )
        self.assertEqual(stats["duplicates_dropped"], 1)
        self.assertEqual(stats["infs_replaced_with_nan"], 1)
        self.assertEqual(stats["negative_durations_marked_nan"], 1)
        self.assertEqual(len(cleaned), 11)
        self.assertIn("is_malicious", cleaned.columns)
        self.assertEqual(int(cleaned["is_malicious"].sum()), 6)

    def test_derived_features_and_train_only_fit(self) -> None:
        bundle = load_single_csv(
            FIXTURE_CSV,
            capture_day="Synthetic",
            capture_session="synthetic_test",
            block_size=3,
        )
        cleaned, _ = clean_dataframe(bundle.df)
        featured = add_derived_flow_features(cleaned)
        feature_cols = select_feature_columns(featured)
        self.assertNotIn("label", feature_cols)
        self.assertNotIn("is_malicious", feature_cols)
        self.assertNotIn("source_sha256", feature_cols)
        self.assertIn("fwd_packet_ratio", feature_cols)
        self.assertIn("log1p_flow_bytes_s", feature_cols)
        self.assertIn("is_well_known_port", feature_cols)

        # Calling transform before fit must fail loudly.
        unfitted = LeakSafePreprocessor(scaler_type="robust")
        with self.assertRaises(RuntimeError):
            unfitted.transform(featured)

        # Verify statistics come strictly from train rows (val outlier must not shift train mean).
        split_series, _ = build_group_aware_split(featured, group_col="temporal_block_id", seed=7)
        train_df = featured.loc[split_series == "train"].copy()
        val_df = featured.loc[split_series == "val"].copy()

        val_extreme = val_df.copy()
        val_extreme["total_fwd_packets"] = 1e9

        prep = LeakSafePreprocessor(scaler_type="standard").fit_on_train(train_df)
        train_mat = prep.transform(train_df)
        val_normal_mat = prep.transform(val_df)
        val_extreme_mat = prep.transform(val_extreme)

        self.assertFalse(np.isnan(train_mat.to_numpy()).any())
        self.assertFalse(np.isnan(val_normal_mat.to_numpy()).any())
        # Fit state must remain untouched by val values.
        self.assertGreater(val_extreme_mat["total_fwd_packets"].mean(), 100.0)

    def test_group_aware_split_has_zero_leakage_and_is_reproducible(self) -> None:
        bundle = load_single_csv(
            FIXTURE_CSV,
            capture_day="Synthetic",
            capture_session="synthetic_test",
            block_size=2,
        )
        s1, m1 = build_group_aware_split(bundle.df, group_col="temporal_block_id", seed=42)
        s2, m2 = build_group_aware_split(bundle.df, group_col="temporal_block_id", seed=42)
        pd.testing.assert_series_equal(s1, s2)
        self.assertEqual(m1["groups"], m2["groups"])
        self.assertTrue(m1["leakage_check_passed"])

        # Explicit leakage guard check.
        with self.assertRaises(AssertionError):
            assert_zero_group_leakage({"g1", "g2"}, {"g2", "g3"}, {"g4"})

        with tempfile.TemporaryDirectory() as tmp:
            out = save_split_manifest(m1, Path(tmp) / "manifest.json")
            reloaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(reloaded["seed"], 42)

    def test_eda_summary_and_verify_empty_dir(self) -> None:
        bundle = load_single_csv(
            FIXTURE_CSV,
            capture_day="Synthetic",
            capture_session="synthetic_test",
            block_size=3,
        )
        summary = compute_eda_summary(bundle.df, file_reports=[bundle.report])
        self.assertEqual(summary["row_count"], 12)
        self.assertIn("BENIGN", summary["label_counts"])
        self.assertEqual(len(summary["file_validation_reports"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            status = verify_dataset_directory(Path(tmp))
            self.assertFalse(status["complete"])
            self.assertEqual(status["expected_file_count"], 8)
            self.assertEqual(status["present_file_count"], 0)


if __name__ == "__main__":
    unittest.main()
