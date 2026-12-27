"""CLI entrypoint for Phase 1 CIC-IDS2017 verification, EDA, and preprocessing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml_engine.feature_engineering.flow_features import (
    LeakSafePreprocessor,
    add_derived_flow_features,
)
from ml_engine.preprocessing.cicids2017_loader import (
    load_cicids2017_directory,
    verify_dataset_directory,
)
from ml_engine.preprocessing.config import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
)
from ml_engine.preprocessing.eda import compute_eda_summary, save_eda_summary
from ml_engine.preprocessing.schema import clean_dataframe
from ml_engine.preprocessing.splits import build_group_aware_split, save_split_manifest


def _export_table(df, base_path: Path) -> Path:
    """Export as Parquet when pyarrow is available, else CSV."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow  # noqa: F401

        target = base_path.with_suffix(".parquet")
        df.to_parquet(target, index=False)
        return target
    except ImportError:
        target = base_path.with_suffix(".csv")
        df.to_csv(target, index=False)
        return target


def main() -> None:
    parser = argparse.ArgumentParser(description="SECUENCE Phase 1 CIC-IDS2017 Pipeline")
    parser.add_argument(
        "--mode",
        choices=("verify", "eda", "build"),
        required=True,
        help="verify: check raw CSVs; eda: emit EDA JSON; build: clean, engineer, split & export",
    )
    parser.add_argument("--input-dir", type=Path, default=Path(DEFAULT_RAW_DIR))
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--manifest-dir", type=Path, default=Path(DEFAULT_MANIFEST_DIR))
    parser.add_argument("--group-col", default="temporal_block_id")
    parser.add_argument("--block-size", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--nrows-per-file", type=int, default=None)
    args = parser.parse_args()

    if args.mode == "verify":
        status = verify_dataset_directory(args.input_dir)
        print(json.dumps(status, indent=2))
        return

    raw_df, reports = load_cicids2017_directory(
        args.input_dir,
        allow_partial=args.allow_partial,
        block_size=args.block_size,
        nrows_per_file=args.nrows_per_file,
    )

    if args.mode == "eda":
        summary = compute_eda_summary(raw_df, file_reports=reports)
        out = save_eda_summary(summary, args.output_dir / "eda_summary.json")
        print(f"Saved EDA summary to {out}")
        return

    cleaned_df, clean_stats = clean_dataframe(raw_df, drop_exact_duplicates=True)
    featured_df = add_derived_flow_features(cleaned_df)
    split_series, manifest = build_group_aware_split(
        featured_df,
        group_col=args.group_col,
        seed=args.seed,
    )
    featured_df["split"] = split_series

    # Fit preprocessor strictly on train split as a sanity check (raw cleaned table exported).
    train_df = featured_df.loc[featured_df["split"] == "train"]
    prep = LeakSafePreprocessor(scaler_type="robust").fit_on_train(train_df)

    manifest["cleaning_stats"] = clean_stats
    manifest["feature_column_count"] = len(prep.feature_columns)

    table_path = _export_table(featured_df, args.output_dir / "cicids2017_featured")
    manifest_path = save_split_manifest(manifest, args.manifest_dir / "cicids2017_split_manifest.json")
    eda_path = save_eda_summary(
        compute_eda_summary(raw_df, file_reports=reports),
        args.output_dir / "eda_summary.json",
    )
    print(
        json.dumps(
            {
                "exported_table": str(table_path),
                "split_manifest": str(manifest_path),
                "eda_summary": str(eda_path),
                "labels_missing_from_train": manifest["labels_missing_from_train"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
