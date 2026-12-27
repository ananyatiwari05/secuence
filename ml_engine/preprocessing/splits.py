"""Reproducible group-aware train/val/test splits preventing session/burst leakage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.preprocessing.config import DATASET_NAME, DATASET_VERSION, TARGET_COLUMN


def build_group_aware_split(
    df: pd.DataFrame,
    *,
    group_col: str = "temporal_block_id",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.Series, dict[str, object]]:
    """Assign every row to train/val/test strictly by group ID.

    No group ID may appear in more than one split. When group_col is
    'temporal_block_id', contiguous traffic bursts stay intact; when group_col
    is 'capture_session' or 'capture_day', whole capture periods stay intact
    (useful for leave-day-out generalisation / zero-day anomaly evaluation).
    """
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in DataFrame.")
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    unique_groups = sorted(df[group_col].dropna().astype(str).unique().tolist())
    if len(unique_groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct groups in '{group_col}' for train/val/test; "
            f"found {len(unique_groups)}."
        )

    rng = np.random.default_rng(seed)
    shuffled = list(unique_groups)
    rng.shuffle(shuffled)

    n_groups = len(shuffled)
    n_train = max(1, int(round(n_groups * train_ratio)))
    n_val = max(1, int(round(n_groups * val_ratio)))
    if n_train + n_val >= n_groups:
        n_train = max(1, n_groups - 2)
        n_val = 1

    train_groups = set(shuffled[:n_train])
    val_groups = set(shuffled[n_train : n_train + n_val])
    test_groups = set(shuffled[n_train + n_val :])

    assert_zero_group_leakage(train_groups, val_groups, test_groups)

    def _map_group(val: object) -> str:
        g = str(val)
        if g in train_groups:
            return "train"
        if g in val_groups:
            return "val"
        return "test"

    split_series = df[group_col].map(_map_group)

    label_breakdown: dict[str, dict[str, int]] = {}
    missing_from_train: list[str] = []
    if TARGET_COLUMN in df.columns:
        all_labels = sorted(df[TARGET_COLUMN].astype(str).unique().tolist())
        for split_name in ("train", "val", "test"):
            subset = df.loc[split_series == split_name, TARGET_COLUMN].astype(str)
            counts = subset.value_counts()
            label_breakdown[split_name] = {k: int(v) for k, v in counts.items()}
        train_labels = set(label_breakdown.get("train", {}).keys())
        missing_from_train = [lbl for lbl in all_labels if lbl not in train_labels]

    manifest: dict[str, object] = {
        "dataset_name": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "group_column": group_col,
        "seed": seed,
        "ratios_requested": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        "group_counts": {
            "train": len(train_groups),
            "val": len(val_groups),
            "test": len(test_groups),
        },
        "row_counts": {
            "train": int((split_series == "train").sum()),
            "val": int((split_series == "val").sum()),
            "test": int((split_series == "test").sum()),
        },
        "groups": {
            "train": sorted(train_groups),
            "val": sorted(val_groups),
            "test": sorted(test_groups),
        },
        "label_counts": label_breakdown,
        "labels_missing_from_train": missing_from_train,
        "leakage_check_passed": True,
    }
    return split_series, manifest


def assert_zero_group_leakage(
    train_groups: set[str],
    val_groups: set[str],
    test_groups: set[str],
) -> None:
    """Fail loudly if any group ID crosses split boundaries."""
    tv = train_groups & val_groups
    tt = train_groups & test_groups
    vt = val_groups & test_groups
    if tv or tt or vt:
        raise AssertionError(
            f"Group leakage detected! train∩val={len(tv)}, train∩test={len(tt)}, val∩test={len(vt)}"
        )


def save_split_manifest(manifest: dict[str, object], output_path: Path) -> Path:
    """Persist reproducible split manifest as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output_path
