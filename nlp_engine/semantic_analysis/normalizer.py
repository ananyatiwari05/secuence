"""Entity normalisation & canonicalisation rules (safe, explicit mappings only)."""

from __future__ import annotations

import re

from nlp_engine.entity_extraction.extractor import PRODUCT_ALIASES

_CVE_FULL_RE = re.compile(r"^CVE-\d{4}-\d{4,7}$", re.IGNORECASE)
_CWE_FULL_RE = re.compile(r"^CWE-\d{1,5}$", re.IGNORECASE)
_ATTACK_FULL_RE = re.compile(r"^T\d{4}(?:\.\d{3})?$", re.IGNORECASE)
_MIT_FULL_RE = re.compile(r"^M\d{4}$", re.IGNORECASE)


def normalize_identifier(raw: str) -> str | None:
    """Canonicalise CVE/CWE/ATT&CK/Mitigation IDs; return None if invalid."""
    cleaned = re.sub(r"[\s\u2010-\u2015]+", "-", str(raw).strip()).upper()
    if any(r.match(cleaned) for r in (_CVE_FULL_RE, _CWE_FULL_RE, _ATTACK_FULL_RE, _MIT_FULL_RE)):
        return cleaned
    return None


def canonicalize_product(raw: str) -> tuple[str, bool]:
    """Map known vendor/product aliases to canonical names; flag unmapped names."""
    key = str(raw).strip().lower()
    if key in PRODUCT_ALIASES:
        return PRODUCT_ALIASES[key], True
    # Return trimmed original string marked mapped=False rather than guessing.
    return str(raw).strip(), False


def parent_attack_technique(attack_id: str) -> str | None:
    """Map subtechnique `T1498.001` -> parent `T1498`."""
    norm = normalize_identifier(attack_id)
    if norm and norm.startswith("T"):
        return norm.split(".")[0]
    return None
