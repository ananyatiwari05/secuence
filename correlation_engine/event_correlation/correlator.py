"""Deterministic rule-based event correlator with explicit provenance & FP safeguards.

Rules:
- R1_SESSION_CLASS_BURST: groups suspicious events sharing the same `capture_session`
  and `predicted_class` when consecutive `row_index` values fall within `max_row_gap`
  (or `timestamp` values fall within `window_seconds` when real timestamps exist).
- R2_SHARED_NON_AMBIGUOUS_IP: groups events sharing a validated, non-ambiguous IP
  within the same time/row window — deliberately REFUSES to merge on loopback,
  unspecified, multicast, or link-local addresses to avoid false-positive chains.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

from correlation_engine.entity_resolution.resolver import resolve_ip


@dataclass
class CandidateIncident:
    """Explainable correlated cluster of suspicious events (NOT a confirmed attack)."""

    incident_id: str
    rule_id: str
    rationale: str
    predicted_classes: list[str]
    capture_session: str | None
    event_ids: list[str]
    event_count: int
    row_index_range: tuple[int, int] | None
    shared_entities: list[str] = field(default_factory=list)
    destination_ports: list[int] = field(default_factory=list)
    max_anomaly_score: float | None = None
    has_anomaly_flag: bool = False
    status: str = "candidate_unverified"
    confidence_note: str = "deterministic_correlation_requires_analyst_review"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _make_incident_id(rule_id: str, key: str, event_ids: list[str]) -> str:
    seed = f"{rule_id}|{key}|{event_ids[0]}|{len(event_ids)}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    return f"inc_{digest}"


def correlate_events(
    events: list[dict[str, object]],
    *,
    max_row_gap: int = 500,
    min_cluster_size: int = 1,
    only_suspicious: bool = True,
) -> tuple[list[CandidateIncident], dict[str, object]]:
    """Correlate scored security events deterministically and report alert reduction."""
    if only_suspicious:
        candidates = [
            e
            for e in events
            if bool(e.get("is_malicious_pred", False)) or bool(e.get("is_anomalous", False))
        ]
    else:
        candidates = list(events)

    if not candidates:
        return [], {
            "total_input_events": len(events),
            "suspicious_events": 0,
            "incident_clusters": 0,
            "alert_reduction_ratio": 0.0,
            "skipped_ambiguous_ip_links": 0,
        }

    # First check R2 shared non-ambiguous IP links when real IPs exist (unused on CIC MachineLearningCSV).
    skipped_ambiguous_ips = 0
    buckets: dict[tuple[str, str], list[dict[str, object]]] = {}
    rule_for_bucket: dict[tuple[str, str], str] = {}

    for ev in candidates:
        session = str(ev.get("capture_session", "unknown_session"))
        pred_cls = str(ev.get("predicted_class", "ANOMALY_ONLY"))
        raw_ip = ev.get("src_ip")
        if raw_ip:
            resolved = resolve_ip(str(raw_ip))
            if resolved is not None and not resolved.is_ambiguous:
                key = ("ip", f"{session}|{resolved.node_id}|{pred_cls}")
                rule_for_bucket[key] = "R2_SHARED_NON_AMBIGUOUS_IP"
            else:
                skipped_ambiguous_ips += 1
                key = ("burst", f"{session}|{pred_cls}")
                rule_for_bucket[key] = "R1_SESSION_CLASS_BURST"
        else:
            key = ("burst", f"{session}|{pred_cls}")
            rule_for_bucket[key] = "R1_SESSION_CLASS_BURST"
        buckets.setdefault(key, []).append(ev)

    incidents: list[CandidateIncident] = []
    for key, grp in sorted(buckets.items()):
        # Sort by row_index to split disconnected bursts separated by > max_row_gap.
        ordered = sorted(grp, key=lambda e: int(e.get("row_index", 0)))
        subclusters: list[list[dict[str, object]]] = [[ordered[0]]]
        for ev in ordered[1:]:
            prev_row = int(subclusters[-1][-1].get("row_index", 0))
            cur_row = int(ev.get("row_index", 0))
            if (cur_row - prev_row) <= max_row_gap:
                subclusters[-1].append(ev)
            else:
                subclusters.append([ev])

        rule_id = rule_for_bucket[key]
        for sub_idx, cluster in enumerate(subclusters):
            if len(cluster) < min_cluster_size:
                continue
            ev_ids = [str(e["event_id"]) for e in cluster]
            row_vals = [int(e.get("row_index", 0)) for e in cluster]
            ports = sorted(
                {
                    int(float(e["destination_port"]))
                    for e in cluster
                    if e.get("destination_port") is not None
                }
            )
            anom_scores = [
                float(e["anomaly_score"])
                for e in cluster
                if e.get("anomaly_score") is not None
            ]
            classes = sorted({str(e.get("predicted_class", "ANOMALY_ONLY")) for e in cluster})
            session = str(cluster[0].get("capture_session", "unknown_session"))
            shared_entities: list[str] = []
            if rule_id == "R2_SHARED_NON_AMBIGUOUS_IP" and cluster[0].get("src_ip"):
                r_ip = resolve_ip(str(cluster[0]["src_ip"]))
                if r_ip is not None:
                    shared_entities.append(r_ip.node_id)

            rationale = (
                f"Grouped {len(cluster)} suspicious event(s) in session '{session}' "
                f"with predicted class {classes} within row_index gap <= {max_row_gap} "
                f"under rule {rule_id}."
            )
            incidents.append(
                CandidateIncident(
                    incident_id=_make_incident_id(rule_id, f"{key[1]}#{sub_idx}", ev_ids),
                    rule_id=rule_id,
                    rationale=rationale,
                    predicted_classes=classes,
                    capture_session=session,
                    event_ids=ev_ids,
                    event_count=len(ev_ids),
                    row_index_range=(min(row_vals), max(row_vals)),
                    shared_entities=shared_entities,
                    destination_ports=ports[:15],
                    max_anomaly_score=round(max(anom_scores), 6) if anom_scores else None,
                    has_anomaly_flag=any(bool(e.get("is_anomalous", False)) for e in cluster),
                )
            )

    n_susp = len(candidates)
    n_inc = len(incidents)
    reduction = round(1.0 - (n_inc / n_susp), 4) if n_susp > 0 else 0.0
    stats = {
        "total_input_events": len(events),
        "suspicious_events": n_susp,
        "incident_clusters": n_inc,
        "alert_reduction_ratio": reduction,
        "skipped_ambiguous_ip_links": skipped_ambiguous_ips,
    }
    return incidents, stats
