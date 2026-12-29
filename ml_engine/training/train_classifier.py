"""Offline Phase 3 training, imbalance comparison, port ablation & SHAP script."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.classification.artifacts import save_classifier_artifact
from ml_engine.classification.models import build_classifier, compute_train_sample_weights
from ml_engine.classification.taxonomy import (
    FAMILY_CLASSES,
    LABEL_TO_ID,
    map_labels_to_families,
)
from ml_engine.evaluation import evaluate_multiclass_predictions
from ml_engine.explainability.shap_explainer import compute_tree_shap_summary
from ml_engine.feature_engineering.flow_features import LeakSafePreprocessor
from ml_engine.preprocessing.config import DATASET_NAME, DATASET_VERSION, TARGET_COLUMN

CONSTANT_FEATURES = (
    "bwd_psh_flags",
    "bwd_urg_flags",
    "fwd_avg_bytes_bulk",
    "fwd_avg_packets_bulk",
    "fwd_avg_bulk_rate",
    "bwd_avg_bytes_bulk",
    "bwd_avg_packets_bulk",
    "bwd_avg_bulk_rate",
)


def _cap_per_class(
    df: pd.DataFrame,
    class_col: str,
    max_per_class: dict[str, int],
    default_cap: int,
    seed: int,
) -> pd.DataFrame:
    """Keep ALL rare rows while capping huge majority classes deterministically."""
    parts: list[pd.DataFrame] = []
    for cls_name, grp in df.groupby(class_col):
        cap = max_per_class.get(str(cls_name), default_cap)
        if len(grp) > cap:
            parts.append(grp.sample(n=cap, random_state=seed))
        else:
            parts.append(grp)
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _load_stratified_splits(
    csv_path: Path,
    *,
    drop_cols: set[str],
    seed: int = 42,
    chunksize: int = 200_000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict[str, int]]]:
    """Read 1.7 GB CSV in chunks, preserving ALL rare attacks in train/val/test."""
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    excluded_totals: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}

    for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False):
        keep = [c for c in chunk.columns if c not in drop_cols]
        chunk = chunk[keep]
        for col in chunk.select_dtypes(include=[np.float64]).columns:
            chunk[col] = chunk[col].astype(np.float32)

        mapped, _ = map_labels_to_families(chunk[TARGET_COLUMN])
        chunk["attack_family"] = mapped

        for sp in ("train", "val", "test"):
            sp_chunk = chunk[chunk["split"] == sp]
            if sp_chunk.empty:
                continue
            excl = sp_chunk[sp_chunk["attack_family"].isna()][TARGET_COLUMN].value_counts()
            for lbl, cnt in excl.items():
                excluded_totals[sp][str(lbl)] = excluded_totals[sp].get(str(lbl), 0) + int(cnt)

            valid = sp_chunk[sp_chunk["attack_family"].notna()].copy()
            # Pre-cap BENIGN / huge DoS in chunks so RAM stays comfortably bounded.
            valid = _cap_per_class(
                valid,
                "attack_family",
                max_per_class={"BENIGN": 20_000, "DoS": 15_000, "DDoS": 10_000, "PortScan": 10_000},
                default_cap=50_000,
                seed=seed,
            )
            if sp == "train":
                train_parts.append(valid)
            elif sp == "val":
                val_parts.append(valid)
            else:
                test_parts.append(valid)

    # Final deterministic caps (keeps 100% of rare BruteForce/WebAttack/Bot rows!).
    train_df = _cap_per_class(
        pd.concat(train_parts, ignore_index=True),
        "attack_family",
        max_per_class={"BENIGN": 80_000, "DoS": 40_000, "DDoS": 25_000, "PortScan": 25_000},
        default_cap=20_000,
        seed=seed,
    )
    val_df = _cap_per_class(
        pd.concat(val_parts, ignore_index=True),
        "attack_family",
        max_per_class={"BENIGN": 35_000, "DoS": 15_000, "DDoS": 10_000, "PortScan": 10_000},
        default_cap=10_000,
        seed=seed,
    )
    test_df = _cap_per_class(
        pd.concat(test_parts, ignore_index=True),
        "attack_family",
        max_per_class={"BENIGN": 35_000, "DoS": 15_000, "DDoS": 10_000, "PortScan": 10_000},
        default_cap=10_000,
        seed=seed,
    )
    return train_df, val_df, test_df, excluded_totals


def _fit_and_eval(
    name: str,
    model_key: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    class_weighted: bool,
    scaler_type: str,
    clip_value: float | None,
    seed: int,
) -> tuple[dict[str, object], object, LeakSafePreprocessor, np.ndarray, np.ndarray]:
    preprocessor = LeakSafePreprocessor(scaler_type=scaler_type).fit_on_train(train_df)
    X_tr = preprocessor.transform(train_df).to_numpy(dtype=np.float64)
    X_va = preprocessor.transform(val_df).to_numpy(dtype=np.float64)
    X_te = preprocessor.transform(test_df).to_numpy(dtype=np.float64)
    if clip_value is not None:
        X_tr = np.clip(X_tr, -clip_value, clip_value)
        X_va = np.clip(X_va, -clip_value, clip_value)
        X_te = np.clip(X_te, -clip_value, clip_value)

    y_tr = train_df["attack_family"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    y_va = val_df["attack_family"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    y_te = test_df["attack_family"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)

    clf = build_classifier(
        model_key,
        num_classes=len(FAMILY_CLASSES),
        seed=seed,
        class_weighted=class_weighted,
    )
    t0 = time.perf_counter()
    if model_key == "xgboost":
        sw = compute_train_sample_weights(y_tr, mode="balanced" if class_weighted else "none")
        clf.fit(X_tr, y_tr, sample_weight=sw)
    else:
        clf.fit(X_tr, y_tr)
    fit_sec = round(time.perf_counter() - t0, 3)

    t1 = time.perf_counter()
    val_proba = clf.predict_proba(X_va)
    val_pred = np.argmax(val_proba, axis=1)
    test_proba = clf.predict_proba(X_te)
    test_pred = np.argmax(test_proba, axis=1)
    eval_sec = round(time.perf_counter() - t1, 3)

    val_metrics = evaluate_multiclass_predictions(y_va, val_pred, val_proba, class_names=list(FAMILY_CLASSES))
    test_metrics = evaluate_multiclass_predictions(y_te, test_pred, test_proba, class_names=list(FAMILY_CLASSES))

    print(
        f"[{name}] fit={fit_sec}s | val macro-F1={val_metrics['macro_f1']} | "
        f"test macro-F1={test_metrics['macro_f1']} weighted-F1={test_metrics['weighted_f1']} "
        f"bin-F1={test_metrics['binary_attack_vs_benign']['f1']} FPR={test_metrics['binary_attack_vs_benign']['fpr']}"
    )
    result = {
        "model_key": model_key,
        "class_weighted": class_weighted,
        "scaler_type": scaler_type,
        "feature_count": len(preprocessor.feature_columns),
        "fit_seconds": fit_sec,
        "val_plus_test_predict_seconds": eval_sec,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    return result, clf, preprocessor, X_va, test_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="SECUENCE Phase 3 Supervised ML + SHAP Benchmark")
    parser.add_argument(
        "--featured-csv",
        type=Path,
        default=Path("datasets/processed/cicids2017/cicids2017_featured.csv"),
    )
    parser.add_argument("--artifacts-root", type=Path, default=Path("experiments/models/classifier_phase3"))
    parser.add_argument("--results-json", type=Path, default=Path("experiments/classification_phase3_results.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.perf_counter()
    train_df, val_df, test_df, excluded_counts = _load_stratified_splits(
        args.featured_csv,
        drop_cols=set(CONSTANT_FEATURES),
        seed=args.seed,
    )
    # Exclude non-numeric helper column from LeakSafePreprocessor automatically via dtype,
    # and strip attack_family before passing into preprocessor just to stay explicit.
    tr_feat = train_df.drop(columns=[])
    split_dist = {
        sp: {str(k): int(v) for k, v in df["attack_family"].value_counts().items()}
        for sp, df in (("train", tr_feat), ("val", val_df), ("test", test_df))
    }
    print("Split class counts:", json.dumps(split_dist, indent=2))
    print("Excluded ultra-rare rows:", json.dumps(excluded_counts))

    experiments = [
        ("logistic_regression_unweighted", "logistic_regression", False, "robust", 50.0, False),
        ("logistic_regression_balanced", "logistic_regression", True, "robust", 50.0, False),
        ("decision_tree_balanced", "decision_tree", True, "none", None, False),
        ("random_forest_balanced", "random_forest", True, "none", None, False),
        ("xgboost_unweighted", "xgboost", False, "none", None, False),
        ("xgboost_balanced", "xgboost", True, "none", None, False),
        ("xgboost_balanced_no_dst_port", "xgboost", True, "none", None, True),
    ]

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_version = f"phase3-v1-{run_stamp}"
    results: dict[str, object] = {}
    xgb_for_shap = None
    xgb_prep = None
    xgb_val_df = None
    xgb_X_val = None

    PORT_COLUMNS = ("destination_port", "is_well_known_port", "is_registered_port", "is_ephemeral_port")
    for exp_name, model_key, cw, scaler, clip_v, drop_port in experiments:
        drop_now = [c for c in PORT_COLUMNS if c in train_df.columns] if drop_port else []
        tr_use = train_df.drop(columns=drop_now) if drop_now else train_df
        va_use = val_df.drop(columns=drop_now) if drop_now else val_df
        te_use = test_df.drop(columns=drop_now) if drop_now else test_df

        res, clf, prep, X_va, _ = _fit_and_eval(
            exp_name,
            model_key,
            tr_use,
            va_use,
            te_use,
            class_weighted=cw,
            scaler_type=scaler,
            clip_value=clip_v,
            seed=args.seed,
        )
        results[exp_name] = res

        # Persist best operational artifacts (RF, XGBoost balanced, XGBoost no-dst-port)
        if exp_name in ("random_forest_balanced", "xgboost_balanced", "xgboost_balanced_no_dst_port"):
            save_classifier_artifact(
                args.artifacts_root / exp_name,
                model=clf,
                preprocessor=prep,
                metadata={
                    "model_name": exp_name,
                    "model_version": model_version,
                    "classes": list(FAMILY_CLASSES),
                    "dataset_name": DATASET_NAME,
                    "dataset_version": DATASET_VERSION,
                    "seed": args.seed,
                    "dropped_constant_features": list(CONSTANT_FEATURES),
                    "destination_port_dropped": drop_port,
                    "class_weighted": cw,
                    "val_macro_f1": res["val_metrics"]["macro_f1"],
                    "test_macro_f1": res["test_metrics"]["macro_f1"],
                },
            )
        if exp_name == "xgboost_balanced":
            xgb_for_shap = clf
            xgb_prep = prep
            xgb_val_df = va_use
            xgb_X_val = X_va

    # Compute SHAP global + local explanations on seeded 1,000-row stratified val sample
    # picking concrete examples across different attack families for learning clarity.
    rng = np.random.default_rng(args.seed)
    shap_idx = rng.choice(len(xgb_val_df), size=min(1_000, len(xgb_val_df)), replace=False)
    shap_df = xgb_val_df.iloc[shap_idx].reset_index(drop=True)
    # Place 1 example per attack family first so local_examples span diverse threats!
    picked: list[int] = []
    for fam in ("BENIGN", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot"):
        matches = shap_df.index[shap_df["attack_family"] == fam].tolist()
        if matches:
            picked.append(matches[0])
    remaining = [i for i in range(len(shap_df)) if i not in picked]
    order_idx = picked + remaining
    shap_df = shap_df.iloc[order_idx].reset_index(drop=True)
    X_shap = xgb_prep.transform(shap_df).to_numpy(dtype=np.float64)

    shap_summary = compute_tree_shap_summary(
        xgb_for_shap,
        X_shap,
        feature_names=list(xgb_prep.feature_columns),
        class_names=list(FAMILY_CLASSES),
        max_local_examples=7,
        event_ids=shap_df["event_id"].astype(str).tolist(),
    )

    payload: dict[str, object] = {
        "experiment": "phase3_supervised_classification_and_shap",
        "timestamp_utc": run_stamp,
        "model_version": model_version,
        "dataset_name": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "seed": args.seed,
        "classes": list(FAMILY_CLASSES),
        "excluded_ultra_rare_rows": excluded_counts,
        "split_class_counts": split_dist,
        "dropped_constant_features": list(CONSTANT_FEATURES),
        "total_runtime_seconds": round(time.perf_counter() - t_start, 2),
        "models": results,
        "shap_xgboost_balanced_val": shap_summary,
    }
    args.results_json.parent.mkdir(parents=True, exist_ok=True)
    args.results_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Phase 3 results & SHAP summary to {args.results_json}")


if __name__ == "__main__":
    main()
