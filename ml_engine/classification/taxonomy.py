"""Dataset-supported CIC-IDS2017 attack-family taxonomy mapping.

We explicitly map granular sub-labels into 7 families supported across train/val/test
under our leakage-safe 10k-row temporal-block split, while flagging ultra-rare labels
('Infiltration' = 36 rows, 'Heartbleed' = 11 rows) instead of silently dropping them.
"""

from __future__ import annotations

import pandas as pd

ATTACK_FAMILY_MAP: dict[str, str] = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Bot": "Bot",
}

# Ultra-rare labels excluded from closed-set multi-class training (tracked explicitly).
EXCLUDED_ULTRA_RARE_LABELS: tuple[str, ...] = ("Infiltration", "Heartbleed")

FAMILY_CLASSES: tuple[str, ...] = (
    "BENIGN",
    "DoS",
    "DDoS",
    "PortScan",
    "BruteForce",
    "WebAttack",
    "Bot",
)

LABEL_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(FAMILY_CLASSES)}
ID_TO_LABEL: dict[int, str] = {idx: name for name, idx in LABEL_TO_ID.items()}


def map_labels_to_families(raw_labels: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Map raw CIC-IDS2017 labels to supported family labels and count excluded rows."""
    cleaned = raw_labels.astype(str).str.strip()
    mapped = cleaned.map(ATTACK_FAMILY_MAP)
    excluded_counts_series = cleaned[mapped.isna()].value_counts()
    excluded_counts = {str(k): int(v) for k, v in excluded_counts_series.items()}
    return mapped, excluded_counts
