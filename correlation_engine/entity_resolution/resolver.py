"""Canonical node resolution & ambiguity checks for graph construction."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass

from nlp_engine.semantic_analysis.normalizer import (
    canonicalize_product,
    normalize_identifier,
)

_DOMAIN_RE = re.compile(r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")

# Generic/high-fan-out values that commonly cause false-positive correlation chains.
_COMMON_SHARED_PORTS = frozenset({80, 443, 53})


@dataclass(frozen=True)
class ResolvedEntity:
    """Canonical graph entity with explicit resolution confidence & ambiguity flag."""

    node_id: str
    entity_type: str
    canonical_value: str
    is_ambiguous: bool = False
    ambiguity_reason: str | None = None


def resolve_ip(raw_ip: str) -> ResolvedEntity | None:
    """Validate and canonicalise IPv4/IPv6; flag loopback/unspecified/multicast as ambiguous."""
    try:
        addr = ipaddress.ip_address(str(raw_ip).strip())
    except ValueError:
        return None
    canonical = str(addr)
    ambiguous = addr.is_loopback or addr.is_unspecified or addr.is_multicast or addr.is_link_local
    reason = None
    if addr.is_loopback:
        reason = "loopback_address_shared_across_hosts"
    elif addr.is_unspecified:
        reason = "unspecified_address"
    elif addr.is_multicast:
        reason = "multicast_address"
    elif addr.is_link_local:
        reason = "link_local_non_unique"
    return ResolvedEntity(
        node_id=f"ip:{canonical}",
        entity_type="ip_address",
        canonical_value=canonical,
        is_ambiguous=ambiguous,
        ambiguity_reason=reason,
    )


def resolve_domain(raw_domain: str) -> ResolvedEntity | None:
    """Lowercase, strip trailing dot/scheme, and validate domain syntax."""
    text = str(raw_domain).strip().lower().rstrip(".")
    text = re.sub(r"^https?://", "", text).split("/")[0].split(":")[0]
    if not _DOMAIN_RE.match(text):
        return None
    return ResolvedEntity(
        node_id=f"domain:{text}",
        entity_type="domain",
        canonical_value=text,
        is_ambiguous=False,
    )


def resolve_port(raw_port: int | float | str) -> ResolvedEntity | None:
    """Canonicalise TCP/UDP port; flag ubiquitous ports (80/443/53) as high-fanout ambiguous."""
    try:
        port = int(float(raw_port))
    except (ValueError, TypeError):
        return None
    if port < 0 or port > 65535:
        return None
    ambiguous = port in _COMMON_SHARED_PORTS
    return ResolvedEntity(
        node_id=f"port:{port}",
        entity_type="port",
        canonical_value=str(port),
        is_ambiguous=ambiguous,
        ambiguity_reason="ubiquitous_service_port_high_false_link_risk" if ambiguous else None,
    )


def resolve_security_id(raw_id: str) -> ResolvedEntity | None:
    """Resolve CVE, CWE, ATT&CK technique, or mitigation ID into typed node ID."""
    norm = normalize_identifier(raw_id)
    if norm is None:
        return None
    if norm.startswith("CVE-"):
        return ResolvedEntity(f"vuln:{norm}", "vulnerability", norm)
    if norm.startswith("CWE-"):
        return ResolvedEntity(f"weakness:{norm}", "weakness", norm)
    if norm.startswith("T"):
        return ResolvedEntity(f"technique:{norm}", "technique", norm)
    if norm.startswith("M"):
        return ResolvedEntity(f"mitigation:{norm}", "mitigation", norm)
    return None


def resolve_product(raw_product: str) -> ResolvedEntity:
    """Resolve vendor/product alias; mark unmapped names as low-confidence/ambiguous."""
    canonical, mapped = canonicalize_product(raw_product)
    slug = re.sub(r"[^a-z0-9]+", "_", canonical.lower()).strip("_")
    return ResolvedEntity(
        node_id=f"product:{slug}",
        entity_type="product",
        canonical_value=canonical,
        is_ambiguous=not mapped,
        ambiguity_reason=None if mapped else "unmapped_product_alias",
    )
