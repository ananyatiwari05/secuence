"""Schema normalisation, label cleaning, quality checks, and provenance hashing."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.preprocessing.config import (
    PROVENANCE_COLUMNS,
    REQUIRED_CORE_COLUMNS,
    TARGET_COLUMN,
)

# Matches mojibake / non-ASCII dashes frequently seen in Thursday WebAttacks CSV.
_DASH_VARIANTS_RE = re.compile(r"[\u2010-\u2015\u2212\ufffd\x96\x97]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


@dataclass
class ValidationReport:
    """Data-quality report recorded before dropping or imputing anything."""

    source_file: str
    raw_row_count: int
    raw_col_count: int
    duplicate_column_names_renamed: dict[str, str] = field(default_factory=dict)
    missing_required_columns: list[str] = field(default_factory=list)
    nan_count_total: int = 0
    inf_count_total: int = 0
    nan_columns: dict[str, int] = field(default_factory=dict)
    inf_columns: dict[str, int] = field(default_factory=dict)
    exact_duplicate_rows: int = 0
    negative_flow_duration_rows: int = 0
    label_counts: dict[str, int] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return len(self.missing_required_columns) == 0


def compute_sha256(file_path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file without loading it fully into RAM."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_column_name(name: str) -> str:
    """Convert raw CSV headers (e.g. ' Flow Bytes/s ') to snake_case ('flow_bytes_s')."""
    cleaned = str(name).strip().lower()
    cleaned = _NON_ALNUM_RE.sub("_", cleaned)
    return cleaned.strip("_")


def normalize_columns(columns: list[str]) -> tuple[list[str], dict[str, str]]:
    """Normalise header names and disambiguate duplicates (e.g. repeated Fwd Header Length)."""
    seen: dict[str, int] = {}
    output: list[str] = []
    renamed: dict[str, str] = {}

    for raw in columns:
        base = normalize_column_name(raw)
        count = seen.get(base, 0)
        if count == 0:
            output.append(base)
        else:
            unique = f"{base}_dup{count}"
            output.append(unique)
            renamed[str(raw)] = unique
        seen[base] = count + 1

    return output, renamed


def normalize_label(value: object) -> str:
    """Clean whitespace and en-dash/mojibake artifacts inside CIC-IDS2017 labels."""
    text = str(value).strip()
    text = _DASH_VARIANTS_RE.sub("-", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    # Harmonise 'Web Attack - Brute Force' spacing variants
    text = text.replace(" - ", " - ").replace("Web Attack-", "Web Attack - ")
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    if text.upper() == "BENIGN":
        return "BENIGN"
    return text


def coerce_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert all non-provenance, non-target columns to numeric (errors -> NaN)."""
    result = df.copy()
    excluded = set(PROVENANCE_COLUMNS) | {TARGET_COLUMN, "is_malicious"}
    for col in result.columns:
        if col in excluded:
            continue
        if not pd.api.types.is_numeric_dtype(result[col]):
            result[col] = pd.to_numeric(result[col], errors="coerce")
    return result


def validate_dataframe(
    df: pd.DataFrame,
    source_file: str,
    renamed_duplicates: dict[str, str] | None = None,
) -> ValidationReport:
    """Inspect a normalised DataFrame and produce a non-destructive quality report."""
    report = ValidationReport(
        source_file=source_file,
        raw_row_count=int(len(df)),
        raw_col_count=int(len(df.columns)),
        duplicate_column_names_renamed=renamed_duplicates or {},
    )

    present = set(df.columns)
    report.missing_required_columns = [
        col for col in REQUIRED_CORE_COLUMNS if col not in present
    ]

    feature_cols = [
        c for c in df.columns if c not in set(PROVENANCE_COLUMNS) | {TARGET_COLUMN, "is_malicious"}
    ]
    numeric_df = df[feature_cols].select_dtypes(include=[np.number])

    if not numeric_df.empty:
        nan_series = numeric_df.isna().sum()
        report.nan_columns = {k: int(v) for k, v in nan_series.items() if v > 0}
        report.nan_count_total = int(sum(report.nan_columns.values()))

        inf_mask = np.isinf(numeric_df.to_numpy(dtype=np.float64, copy=False))
        inf_counts = inf_mask.sum(axis=0)
        report.inf_columns = {
            col: int(cnt)
            for col, cnt in zip(numeric_df.columns, inf_counts)
            if cnt > 0
        }
        report.inf_count_total = int(sum(report.inf_columns.values()))

    dup_subset = [c for c in df.columns if c not in PROVENANCE_COLUMNS]
    report.exact_duplicate_rows = int(df.duplicated(subset=dup_subset).sum())

    if "flow_duration" in df.columns and pd.api.types.is_numeric_dtype(df["flow_duration"]):
        report.negative_flow_duration_rows = int((df["flow_duration"] < 0).sum())

    if TARGET_COLUMN in df.columns:
        counts = df[TARGET_COLUMN].value_counts(dropna=False)
        report.label_counts = {str(k): int(v) for k, v in counts.items()}

    return report


def clean_dataframe(
    df: pd.DataFrame,
    *,
    drop_exact_duplicates: bool = True,
    replace_inf_with_nan: bool = True,
    clip_negative_flow_duration: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply deterministic, label-independent cleaning (no imputation/scaling here!).

    Imputation and scaling MUST happen strictly inside LeakSafePreprocessor.fit_on_train
    to prevent train->val/test data leakage.
    """
    cleaned = df.copy()
    stats: dict[str, int] = {
        "rows_before": int(len(cleaned)),
        "duplicates_dropped": 0,
        "infs_replaced_with_nan": 0,
        "negative_durations_marked_nan": 0,
    }

    if TARGET_COLUMN in cleaned.columns:
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map(normalize_label)
        cleaned["is_malicious"] = (cleaned[TARGET_COLUMN] != "BENIGN").astype(np.int8)

    feature_cols = [
        c for c in cleaned.columns if c not in set(PROVENANCE_COLUMNS) | {TARGET_COLUMN, "is_malicious"}
    ]

    if replace_inf_with_nan and feature_cols:
        num_cols = list(cleaned[feature_cols].select_dtypes(include=[np.number]).columns)
        if num_cols:
            values = cleaned[num_cols].to_numpy(dtype=np.float64, copy=False)
            inf_total = int(np.isinf(values).sum())
            if inf_total > 0:
                cleaned[num_cols] = cleaned[num_cols].replace([np.inf, -np.inf], np.nan)
            stats["infs_replaced_with_nan"] = inf_total

    if clip_negative_flow_duration and "flow_duration" in cleaned.columns:
        neg_mask = cleaned["flow_duration"] < 0
        stats["negative_durations_marked_nan"] = int(neg_mask.sum())
        cleaned.loc[neg_mask, "flow_duration"] = np.nan

    if drop_exact_duplicates:
        dedup_cols = [c for c in cleaned.columns if c not in PROVENANCE_COLUMNS]
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
        stats["duplicates_dropped"] = int(before - len(cleaned))

    stats["rows_after"] = int(len(cleaned))
    return cleaned, stats
