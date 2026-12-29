"""Offline Phase 2 training & benchmarking script for CIC-IDS2017 anomaly detectors.

Reads datasets/processed/cicids2017/cicids2017_featured.csv in chunks to keep memory
bounded, fits ONLY on BENIGN training rows (normality assumption), drops the 8 constant
features found in Phase 1 EDA, tunes thresholds strictly on validation data, evaluates
once on test data, and writes versioned model artifacts + JSON benchmark report.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.anomaly_detection.artifacts import save_anomaly_artifact
from ml_engine.anomaly_detection.models import (
    BaseAnomalyDetector,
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
from ml_engine.preprocessing.config import (
    BINARY_TARGET_COLUMN,
    DATASET_NAME,
    DATASET_VERSION,
    TARGET_COLUMN,
)

# Exact 8 zero-variance columns identified in Phase 1 EDA_REPORT.md.
DEFAULT_CONSTANT_FEATURES = (
    "bwd_psh_flags",
    "bwd_urg_flags",
    "fwd_avg_bytes_bulk",
    "fwd_avg_packets_bulk",
    "fwd_avg_bulk_rate",
    "bwd_avg_bytes_bulk",
    "bwd_avg_packets_bulk",
    "bwd_avg_bulk_rate",
)


def _sample_split_from_csv(
    csv_path: Path,
    *,
    drop_cols: set[str],
    max_benign_train: int,
    max_val_rows: int,
    max_test_rows: int,
    seed: int = 42,
    chunksize: int = 200_000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Collect reproducible, bounded splits in one chunked pass over the 1.7 GB CSV."""
    rng = np.random.default_rng(seed)

    # Reservoir-style deterministic per-chunk quotas keep runtime & RAM fast on laptop.
    train_chunks: list[pd.DataFrame] = []
    val_chunks: list[pd.DataFrame] = []
    test_chunks: list[pd.DataFrame] = []
    totals = {"train_benign_seen": 0, "val_seen": 0, "test_seen": 0}

    for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False):
        keep = [c for c in chunk.columns if c not in drop_cols]
        chunk = chunk[keep]

        # Downcast numeric columns to float32 to halve RAM footprint.
        for col in chunk.select_dtypes(include=[np.float64]).columns:
            chunk[col] = chunk[col].astype(np.float32)

        tr = chunk[(chunk["split"] == "train") & (chunk[BINARY_TARGET_COLUMN] == 0)]
        va = chunk[chunk["split"] == "val"]
        te = chunk[chunk["split"] == "test"]

        totals["train_benign_seen"] += len(tr)
        totals["val_seen"] += len(va)
        totals["test_seen"] += len(te)

        # Retain generous stratified pool (up to 15% per chunk for fast exact subsampling later).
        if not tr.empty:
            frac = min(1.0, (max_benign_train * 1.4) / 1_500_000)
            train_chunks.append(tr.sample(frac=max(frac, 0.05), random_state=int(rng.integers(0, 1_000_000))))
        if not va.empty:
            frac = min(1.0, (max_val_rows * 1.5) / 378_000)
            val_chunks.append(va.sample(frac=max(frac, 0.10), random_state=int(rng.integers(0, 1_000_000))))
        if not te.empty:
            frac = min(1.0, (max_test_rows * 1.5) / 363_000)
            test_chunks.append(te.sample(frac=max(frac, 0.10), random_state=int(rng.integers(0, 1_000_000))))

    train_pool = pd.concat(train_chunks, ignore_index=True)
    val_pool = pd.concat(val_chunks, ignore_index=True)
    test_pool = pd.concat(test_chunks, ignore_index=True)

    train_df = train_pool.sample(n=min(max_benign_train, len(train_pool)), random_state=seed).reset_index(drop=True)
    val_df = val_pool.sample(n=min(max_val_rows, len(val_pool)), random_state=seed).reset_index(drop=True)
    test_df = test_pool.sample(n=min(max_test_rows, len(test_pool)), random_state=seed).reset_index(drop=True)
    return train_df, val_df, test_df, totals


def run_phase2_experiment(
    *,
    featured_csv: Path,
    artifacts_root: Path,
    results_json: Path,
    max_benign_train: int = 100_000,
    max_val_rows: int = 60_000,
    max_test_rows: int = 60_000,
    lof_train_size: int = 15_000,
    ocsvm_train_size: int = 10_000,
    eval_subset_heavy: int = 25_000,
    threshold_strategy: str = "target_fpr_0.05",
    seed: int = 42,
) -> dict[str, object]:
    """Train, threshold-tune on val, evaluate on test, and persist all 4 Phase 2 models."""
    t_start = time.perf_counter()
    train_df, val_df, test_df, pool_totals = _sample_split_from_csv(
        featured_csv,
        drop_cols=set(DEFAULT_CONSTANT_FEATURES),
        max_benign_train=max_benign_train,
        max_val_rows=max_val_rows,
        max_test_rows=max_test_rows,
        seed=seed,
    )

    # Fit preprocessor strictly on BENIGN training rows only.
    preprocessor = LeakSafePreprocessor(scaler_type="robust").fit_on_train(train_df)
    X_train_full = preprocessor.transform(train_df).to_numpy(dtype=np.float64)
    X_val_full = preprocessor.transform(val_df).to_numpy(dtype=np.float64)
    X_test_full = preprocessor.transform(test_df).to_numpy(dtype=np.float64)

    # Seeded smaller subsets strictly for O(n^2) LOF & One-Class SVM runtime feasibility.
    rng = np.random.default_rng(seed)
    val_sub_idx = rng.choice(len(val_df), size=min(eval_subset_heavy, len(val_df)), replace=False)
    test_sub_idx = rng.choice(len(test_df), size=min(eval_subset_heavy, len(test_df)), replace=False)
    val_sub_df = val_df.iloc[val_sub_idx].reset_index(drop=True)
    test_sub_df = test_df.iloc[test_sub_idx].reset_index(drop=True)

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    specs: list[tuple[str, BaseAnomalyDetector, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]] = [
        (
            "robust_zscore_baseline",
            RobustZScoreBaseline(clip_z=20.0, aggregation="rms"),
            X_train_full,
            X_val_full,
            X_test_full,
            val_df,
            test_df,
        ),
        (
            "isolation_forest",
            IsolationForestDetector(
                n_estimators=200,
                max_samples=256,
                contamination="auto",
                random_state=seed,
                n_jobs=-1,
            ),
            X_train_full,
            X_val_full,
            X_test_full,
            val_df,
            test_df,
        ),
        (
            "local_outlier_factor",
            LOFDetector(n_neighbors=35, clip_value=50.0, n_jobs=-1),
            X_train_full[: min(lof_train_size, len(X_train_full))],
            X_val_full[val_sub_idx],
            X_test_full[test_sub_idx],
            val_sub_df,
            test_sub_df,
        ),
        (
            "one_class_svm",
            OneClassSVMDetector(kernel="rbf", nu=0.01, gamma="scale", clip_value=50.0),
            X_train_full[: min(ocsvm_train_size, len(X_train_full))],
            X_val_full[val_sub_idx],
            X_test_full[test_sub_idx],
            val_sub_df,
            test_sub_df,
        ),
    ]

    model_results: dict[str, object] = {}

    for name, detector, X_tr, X_va, X_te, df_va, df_te in specs:
        t0 = time.perf_counter()
        detector.fit(X_tr)
        fit_sec = round(time.perf_counter() - t0, 3)

        t1 = time.perf_counter()
        val_scores = detector.score(X_va)
        val_score_sec = round(time.perf_counter() - t1, 3)

        t2 = time.perf_counter()
        test_scores = detector.score(X_te)
        test_score_sec = round(time.perf_counter() - t2, 3)

        y_va = df_va[BINARY_TARGET_COLUMN].to_numpy(dtype=np.int8)
        y_te = df_te[BINARY_TARGET_COLUMN].to_numpy(dtype=np.int8)

        val_ops = compute_operating_points(val_scores, y_va)
        chosen = select_threshold_on_val(val_scores, y_va, strategy=threshold_strategy)
        thr = float(chosen["threshold"])

        val_eval = evaluate_anomaly_predictions(
            val_scores,
            y_va,
            thr,
            labels=df_va[TARGET_COLUMN],
            block_ids=df_va["temporal_block_id"],
            row_indices=df_va["row_index"],
        )
        test_eval = evaluate_anomaly_predictions(
            test_scores,
            y_te,
            thr,
            labels=df_te[TARGET_COLUMN],
            block_ids=df_te["temporal_block_id"],
            row_indices=df_te["row_index"],
        )

        # Save versioned artifact directory.
        model_version = f"phase2-v1-{run_stamp}"
        save_anomaly_artifact(
            artifacts_root / name,
            detector=detector,
            preprocessor=preprocessor,
            metadata={
                "model_version": model_version,
                "dataset_name": DATASET_NAME,
                "dataset_version": DATASET_VERSION,
                "seed": seed,
                "fit_benign_rows": int(len(X_tr)),
                "val_eval_rows": int(len(X_va)),
                "test_eval_rows": int(len(X_te)),
                "dropped_constant_features": list(DEFAULT_CONSTANT_FEATURES),
                "threshold": thr,
                "threshold_strategy": threshold_strategy,
                "inputs_clipped_to_50": name in ("local_outlier_factor", "one_class_svm"),
                "fit_seconds": fit_sec,
                "test_inference_seconds": test_score_sec,
            },
        )

        model_results[name] = {
            "model_version": model_version,
            "fit_benign_rows": int(len(X_tr)),
            "val_eval_rows": int(len(X_va)),
            "test_eval_rows": int(len(X_te)),
            "inputs_clipped_to_50": name in ("local_outlier_factor", "one_class_svm"),
            "hyperparameters": detector.get_params(),
            "fit_seconds": fit_sec,
            "val_score_seconds": val_score_sec,
            "test_score_seconds": test_score_sec,
            "val_operating_points": val_ops,
            "val_metrics_chosen_threshold": val_eval,
            "test_metrics_frozen_threshold": test_eval,
        }
        print(
            f"[{name}] fit={fit_sec}s | val ROC-AUC={val_eval['roc_auc']} | "
            f"test P={test_eval['precision']} R={test_eval['recall']} F1={test_eval['f1']} "
            f"FPR={test_eval['fpr']} ROC-AUC={test_eval['roc_auc']} PR-AUC={test_eval['pr_auc']}"
        )

    summary: dict[str, object] = {
        "experiment": "phase2_unsupervised_anomaly_detection",
        "timestamp_utc": run_stamp,
        "dataset_name": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "seed": seed,
        "feature_count": len(preprocessor.feature_columns),
        "dropped_constant_features": list(DEFAULT_CONSTANT_FEATURES),
        "scaler_type": preprocessor.scaler_type,
        "threshold_strategy": threshold_strategy,
        "pool_totals_seen": pool_totals,
        "total_runtime_seconds": round(time.perf_counter() - t_start, 2),
        "models": model_results,
    }
    results_json.parent.mkdir(parents=True, exist_ok=True)
    results_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Phase 2 results to {results_json}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SECUENCE Phase 2 Anomaly Training & Benchmark")
    parser.add_argument(
        "--featured-csv",
        type=Path,
        default=Path("datasets/processed/cicids2017/cicids2017_featured.csv"),
    )
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=Path("experiments/models/anomaly_phase2"),
    )
    parser.add_argument(
        "--results-json",
        type=Path,
        default=Path("experiments/anomaly_phase2_results.json"),
    )
    parser.add_argument("--max-benign-train", type=int, default=100_000)
    parser.add_argument("--max-val-rows", type=int, default=60_000)
    parser.add_argument("--max-test-rows", type=int, default=60_000)
    parser.add_argument("--lof-train-size", type=int, default=15_000)
    parser.add_argument("--ocsvm-train-size", type=int, default=10_000)
    parser.add_argument("--eval-subset-heavy", type=int, default=25_000)
    parser.add_argument("--threshold-strategy", default="target_fpr_0.05")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_phase2_experiment(
        featured_csv=args.featured_csv,
        artifacts_root=args.artifacts_root,
        results_json=args.results_json,
        max_benign_train=args.max_benign_train,
        max_val_rows=args.max_val_rows,
        max_test_rows=args.max_test_rows,
        lof_train_size=args.lof_train_size,
        ocsvm_train_size=args.ocsvm_train_size,
        eval_subset_heavy=args.eval_subset_heavy,
        threshold_strategy=args.threshold_strategy,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
