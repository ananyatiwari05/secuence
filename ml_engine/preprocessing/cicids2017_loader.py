"""CIC-IDS2017 dataset-specific loader with provenance tracking and file verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ml_engine.preprocessing.config import (
    CICIDS2017_FILES,
    DATASET_NAME,
    DATASET_VERSION,
    TARGET_COLUMN,
    CaptureFileSpec,
)
from ml_engine.preprocessing.schema import (
    ValidationReport,
    coerce_numeric_features,
    compute_sha256,
    normalize_columns,
    normalize_label,
    validate_dataframe,
)


@dataclass
class LoadedFileBundle:
    """Loaded and validated table alongside its non-destructive quality report."""

    df: pd.DataFrame
    report: ValidationReport
    source_sha256: str
    encoding_used: str


def verify_dataset_directory(raw_dir: Path) -> dict[str, object]:
    """Check which official CIC-IDS2017 CSV files are present in raw_dir."""
    present: list[dict[str, object]] = []
    missing: list[str] = []

    for spec in CICIDS2017_FILES:
        candidate = raw_dir / spec.filename
        if candidate.is_file():
            present.append(
                {
                    "filename": spec.filename,
                    "size_bytes": int(candidate.stat().st_size),
                    "capture_day": spec.capture_day,
                    "capture_session": spec.capture_session,
                }
            )
        else:
            missing.append(spec.filename)

    return {
        "dataset_name": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "raw_dir": str(raw_dir),
        "expected_file_count": len(CICIDS2017_FILES),
        "present_file_count": len(present),
        "complete": len(missing) == 0,
        "present": present,
        "missing": missing,
    }


def _read_csv_with_fallback(file_path: Path, nrows: int | None = None) -> tuple[pd.DataFrame, str]:
    """Read CIC-IDS2017 CSV handling UTF-8 BOM and cp1252 en-dash encoding quirks."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            df = pd.read_csv(
                file_path,
                encoding=encoding,
                low_memory=False,
                nrows=nrows,
            )
            return df, encoding
        except UnicodeDecodeError:
            continue
    # Final defensive fallback (should not be needed for official UNB files).
    df = pd.read_csv(file_path, encoding="latin-1", low_memory=False, nrows=nrows)
    return df, "latin-1"


def assign_temporal_blocks(
    row_indices: pd.Series,
    capture_session: str,
    block_size: int = 10_000,
) -> pd.Series:
    """Assign contiguous row-order block IDs inside one capture session.

    Used for group-aware within-session splitting so adjacent flows from the same
    burst stay inside the same split rather than leaking across train and test.
    """
    if block_size <= 0:
        raise ValueError("block_size must be a positive integer.")
    block_numbers = row_indices // block_size
    return block_numbers.map(lambda b: f"{capture_session}__blk_{int(b):04d}")


def load_single_csv(
    file_path: Path,
    *,
    capture_day: str,
    capture_session: str,
    block_size: int = 10_000,
    nrows: int | None = None,
) -> LoadedFileBundle:
    """Load one CIC-IDS2017-schema CSV, attach provenance, and validate non-destructively."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    sha256 = compute_sha256(file_path)
    df, encoding = _read_csv_with_fallback(file_path, nrows=nrows)

    normalized_cols, renamed_dups = normalize_columns(list(df.columns))
    df.columns = normalized_cols

    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = df[TARGET_COLUMN].map(normalize_label)

    df = coerce_numeric_features(df)

    row_idx = pd.RangeIndex(start=0, stop=len(df), step=1)
    df["row_index"] = row_idx
    df["dataset_name"] = DATASET_NAME
    df["dataset_version"] = DATASET_VERSION
    df["source_file"] = file_path.name
    df["source_sha256"] = sha256
    df["capture_day"] = capture_day
    df["capture_session"] = capture_session
    df["temporal_block_id"] = assign_temporal_blocks(
        pd.Series(row_idx, index=df.index),
        capture_session=capture_session,
        block_size=block_size,
    )
    df["event_id"] = df["row_index"].map(lambda i: f"{capture_session}:{int(i):07d}")

    report = validate_dataframe(df, source_file=file_path.name, renamed_duplicates=renamed_dups)
    return LoadedFileBundle(
        df=df,
        report=report,
        source_sha256=sha256,
        encoding_used=encoding,
    )


def load_cicids2017_directory(
    raw_dir: Path,
    *,
    allow_partial: bool = False,
    block_size: int = 10_000,
    nrows_per_file: int | None = None,
) -> tuple[pd.DataFrame, list[ValidationReport]]:
    """Load all official CIC-IDS2017 files present in raw_dir."""
    available: list[tuple[CaptureFileSpec, Path]] = []
    missing: list[str] = []

    for spec in CICIDS2017_FILES:
        path = raw_dir / spec.filename
        if path.is_file():
            available.append((spec, path))
        else:
            missing.append(spec.filename)

    if not available:
        raise FileNotFoundError(
            f"No official CIC-IDS2017 CSV files found in {raw_dir}. "
            "See docs/01_DATA_AND_PREPROCESSING/DATASET_DOCUMENTATION.md for download steps."
        )
    if missing and not allow_partial:
        raise FileNotFoundError(
            f"Missing {len(missing)} official CIC-IDS2017 CSV file(s): {missing}. "
            "Pass allow_partial=True only for deliberate subset inspection."
        )

    frames: list[pd.DataFrame] = []
    reports: list[ValidationReport] = []
    for spec, path in available:
        bundle = load_single_csv(
            path,
            capture_day=spec.capture_day,
            capture_session=spec.capture_session,
            block_size=block_size,
            nrows=nrows_per_file,
        )
        if not bundle.report.is_valid:
            raise ValueError(
                f"Schema validation failed for {spec.filename}; "
                f"missing required columns: {bundle.report.missing_required_columns}"
            )
        frames.append(bundle.df)
        reports.append(bundle.report)

    combined = pd.concat(frames, ignore_index=True)
    return combined, reports
