"""Derived network-flow features and train-only imputation/scaling pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler

from ml_engine.preprocessing.config import (
    BINARY_TARGET_COLUMN,
    PROVENANCE_COLUMNS,
    TARGET_COLUMN,
)

# Small constant avoids division-by-zero without peeking at data statistics.
_EPS = 1e-6


def add_derived_flow_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-local, label-independent behavioural flow features.

    All transformations depend strictly on the single observed flow row (never global
    dataset statistics and never target labels), so they cannot leak across splits.
    """
    out = df.copy()

    if {"total_fwd_packets", "total_backward_packets"}.issubset(out.columns):
        total_pkts = out["total_fwd_packets"].fillna(0) + out["total_backward_packets"].fillna(0)
        out["total_packets_derived"] = total_pkts
        out["fwd_packet_ratio"] = out["total_fwd_packets"].fillna(0) / (total_pkts + _EPS)

    if {"total_length_of_fwd_packets", "total_length_of_bwd_packets"}.issubset(out.columns):
        total_bytes = (
            out["total_length_of_fwd_packets"].fillna(0)
            + out["total_length_of_bwd_packets"].fillna(0)
        )
        out["total_bytes_derived"] = total_bytes
        out["fwd_byte_ratio"] = out["total_length_of_fwd_packets"].fillna(0) / (total_bytes + _EPS)
        if "total_packets_derived" in out.columns:
            out["bytes_per_packet_derived"] = total_bytes / (out["total_packets_derived"] + _EPS)

    if "flow_duration" in out.columns:
        duration_sec = out["flow_duration"].clip(lower=0) / 1_000_000.0
        out["flow_duration_sec"] = duration_sec
        out["log1p_flow_duration"] = np.log1p(out["flow_duration"].clip(lower=0))

    for col in ("flow_bytes_s", "flow_packets_s"):
        if col in out.columns:
            out[f"log1p_{col}"] = np.log1p(out[col].clip(lower=0))

    if "destination_port" in out.columns:
        port = out["destination_port"]
        out["is_well_known_port"] = ((port >= 0) & (port <= 1023)).astype(np.int8)
        out["is_registered_port"] = ((port >= 1024) & (port <= 49151)).astype(np.int8)
        out["is_ephemeral_port"] = ((port >= 49152) & (port <= 65535)).astype(np.int8)

    return out


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return ordered numeric feature columns excluding provenance and target columns."""
    excluded = set(PROVENANCE_COLUMNS) | {TARGET_COLUMN, BINARY_TARGET_COLUMN, "split"}
    return [
        col
        for col in df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
    ]


@dataclass
class LeakSafePreprocessor:
    """Fits median imputation + optional scaling strictly on the training split."""

    scaler_type: str = "robust"  # "robust" | "standard" | "none"
    feature_columns: list[str] = field(default_factory=list)
    imputer: SimpleImputer = field(init=False)
    scaler: RobustScaler | StandardScaler | None = field(init=False, default=None)
    _is_fitted: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median")
        if self.scaler_type == "robust":
            self.scaler = RobustScaler()
        elif self.scaler_type == "standard":
            self.scaler = StandardScaler()
        elif self.scaler_type == "none":
            self.scaler = None
        else:
            raise ValueError(f"Unsupported scaler_type: {self.scaler_type}")

    def fit_on_train(self, train_df: pd.DataFrame) -> "LeakSafePreprocessor":
        """Fit imputer and scaler using ONLY training rows."""
        self.feature_columns = select_feature_columns(train_df)
        if not self.feature_columns:
            raise ValueError("No numeric feature columns found in training DataFrame.")
        matrix = train_df[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        imputed = self.imputer.fit_transform(matrix)
        if self.scaler is not None:
            self.scaler.fit(imputed)
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform any split using statistics learned strictly from training data."""
        if not self._is_fitted:
            raise RuntimeError("LeakSafePreprocessor must be fitted on training data first.")
        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Input DataFrame is missing expected feature columns: {missing}")
        matrix = df[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        imputed = self.imputer.transform(matrix)
        transformed = self.scaler.transform(imputed) if self.scaler is not None else imputed
        return pd.DataFrame(transformed, columns=self.feature_columns, index=df.index)

    def fit_transform_train(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Convenience wrapper fitting strictly on train_df and returning transformed matrix."""
        self.fit_on_train(train_df)
        return self.transform(train_df)
