"""NetworkX MultiDiGraph schema, provenance-tagged ingestion, and traversal helpers.

Node types:
- incident, event, ip_address, domain, port, session
- threat_intel_doc, vulnerability (CVE), weakness (CWE), technique (ATT&CK), mitigation, product

Edge provenance rule: EVERY edge stores `relation`, `evidence_ref`, `source_name`,
`confidence_note`, and (for CVEs) `relation_role` (`primary_subject` vs `prose_mention`).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import networkx as nx

from correlation_engine.entity_resolution.resolver import (
    resolve_domain,
    resolve_ip,
    resolve_port,
    resolve_product,
    resolve_security_id,
)
from correlation_engine.event_correlation.correlator import CandidateIncident
from nlp_engine.semantic_analysis.normalizer import parent_attack_technique

# Transparent, curated hypothesis mapping from Phase 3 CIC-IDS2017 families to ATT&CK.
# Explicitly marked as a hypothesis mapping — NOT confirmed attack attribution!
THREAT_FAMILY_TO_ATTACK_HYPOTHESIS: dict[str, tuple[str, ...]] = {
    "DoS": ("T1499", "T1499.003", "T1498"),
    "DDoS": ("T1498", "T1498.001"),
    "PortScan": ("T1046",),
    "BruteForce": ("T1110", "T1110.001"),
    "WebAttack": ("T1190",),
    "Bot": ("T1071", "T1071.001"),
}

# Explicit MITRE-aligned defensive mitigations for quick graph traversal hints.
ATTACK_TO_MITIGATION_CURATED: dict[str, tuple[str, ...]] = {
    "T1498": ("M1037", "M1030"),
    "T1499": ("M1037",),
    "T1046": ("M1030", "M1037"),
    "T1110": ("M1036", "M1027", "M1032"),
    "T1190": ("M1048", "M1050", "M1051"),
    "T1071": ("M1031", "M1037"),
}


class SecuenceKnowledgeGraph:
    """Wrapper over NetworkX MultiDiGraph enforcing provenance on every node & edge."""

    def __init__(self) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()

    def _add_node(self, node_id: str, entity_type: str, **attrs: object) -> None:
        if node_id not in self.graph:
            self.graph.add_node(node_id, entity_type=entity_type, **attrs)
        else:
            # Fill missing metadata without erasing existing provenance.
            existing = self.graph.nodes[node_id]
            for k, v in attrs.items():
                if k not in existing and v is not None:
                    existing[k] = v

    def _add_edge(
        self,
        src: str,
        dst: str,
        *,
        relation: str,
        evidence_ref: str,
        source_name: str,
        confidence_note: str,
        **extra: object,
    ) -> None:
        # Deduplicate identical (src, dst, relation, evidence_ref) edges.
        if self.graph.has_edge(src, dst):
            for _, data in self.graph[src][dst].items():
                if data.get("relation") == relation and data.get("evidence_ref") == evidence_ref:
                    return
        self.graph.add_edge(
            src,
            dst,
            relation=relation,
            evidence_ref=evidence_ref,
            source_name=source_name,
            confidence_note=confidence_note,
            **extra,
        )

    def ingest_threat_intel_record(self, rec: dict[str, object]) -> None:
        """Add one Phase 4/6 threat-intel document and its provenance-tagged entity edges."""
        doc_id = str(rec["document_id"])
        src_name = str(rec.get("source_name", "unknown"))
        src_url = str(rec.get("source_url", ""))
        self._add_node(
            doc_id,
            "threat_intel_doc",
            doc_type=rec.get("doc_type"),
            title=rec.get("title"),
            source_name=src_name,
            source_url=src_url,
            source_version=rec.get("source_version"),
        )

        # Primary authoritative IDs (high precision, subject role).
        primary_cves = {str(x).upper() for x in rec.get("primary_cve_ids", [])}
        primary_att = {str(x).upper() for x in rec.get("primary_attack_ids", [])}
        primary_mits = {str(x).upper() for x in rec.get("primary_mitigation_ids", [])}

        for cid in sorted(primary_cves):
            ent = resolve_security_id(cid)
            if ent:
                self._add_node(ent.node_id, ent.entity_type, label=ent.canonical_value)
                self._add_edge(
                    doc_id,
                    ent.node_id,
                    relation="DESCRIBES_VULNERABILITY",
                    relation_role="primary_subject",
                    evidence_ref=doc_id,
                    source_name=src_name,
                    confidence_note="authoritative_structured_metadata",
                )

        for aid in sorted(primary_att):
            ent = resolve_security_id(aid)
            if ent:
                self._add_node(ent.node_id, ent.entity_type, label=ent.canonical_value, title=rec.get("title"))
                self._add_edge(
                    doc_id,
                    ent.node_id,
                    relation="DESCRIBES_TECHNIQUE",
                    relation_role="primary_subject",
                    evidence_ref=doc_id,
                    source_name=src_name,
                    confidence_note="authoritative_structured_metadata",
                )
                parent_id = parent_attack_technique(aid)
                if parent_id and parent_id != aid:
                    p_ent = resolve_security_id(parent_id)
                    if p_ent:
                        self._add_node(p_ent.node_id, p_ent.entity_type, label=p_ent.canonical_value)
                        self._add_edge(
                            ent.node_id,
                            p_ent.node_id,
                            relation="SUBTECHNIQUE_OF",
                            evidence_ref=doc_id,
                            source_name=src_name,
                            confidence_note="deterministic_mitre_id_hierarchy",
                        )

        for mid in sorted(primary_mits):
            ent = resolve_security_id(mid)
            if ent:
                self._add_node(ent.node_id, ent.entity_type, label=ent.canonical_value, title=rec.get("title"))
                self._add_edge(
                    doc_id,
                    ent.node_id,
                    relation="DESCRIBES_MITIGATION",
                    relation_role="primary_subject",
                    evidence_ref=doc_id,
                    source_name=src_name,
                    confidence_note="authoritative_structured_metadata",
                )

        # Secondary prose mentions (explicitly distinguished from primary subject!).
        ents = dict(rec.get("extracted_entities") or {})
        for cve in ents.get("cve_ids", []):
            norm_cve = str(cve).upper()
            if norm_cve in primary_cves:
                continue
            ent = resolve_security_id(norm_cve)
            if ent:
                self._add_node(ent.node_id, ent.entity_type, label=ent.canonical_value)
                self._add_edge(
                    doc_id,
                    ent.node_id,
                    relation="MENTIONS_VULNERABILITY",
                    relation_role="prose_mention",
                    evidence_ref=doc_id,
                    source_name=src_name,
                    confidence_note="regex_prose_extraction_secondary_reference",
                )

        for cwe in ents.get("cwe_ids", []):
            ent = resolve_security_id(str(cwe))
            if ent:
                self._add_node(ent.node_id, ent.entity_type, label=ent.canonical_value)
                self._add_edge(
                    doc_id,
                    ent.node_id,
                    relation="HAS_WEAKNESS",
                    evidence_ref=doc_id,
                    source_name=src_name,
                    confidence_note="extracted_cwe_reference",
                )

        for prod in ents.get("products_canonical", []):
            p_ent = resolve_product(str(prod))
            self._add_node(
                p_ent.node_id,
                p_ent.entity_type,
                label=p_ent.canonical_value,
                is_ambiguous=p_ent.is_ambiguous,
            )
            self._add_edge(
                doc_id,
                p_ent.node_id,
                relation="MENTIONS_PRODUCT",
                evidence_ref=doc_id,
                source_name=src_name,
                confidence_note="alias_lexicon_match" if not p_ent.is_ambiguous else "unmapped_product_low_confidence",
            )

    def link_curated_mitigations(self) -> None:
        """Connect core ATT&CK techniques to curated defensive mitigations."""
        for tech_id, mit_ids in ATTACK_TO_MITIGATION_CURATED.items():
            t_node = f"technique:{tech_id}"
            self._add_node(t_node, "technique", label=tech_id)
            for mid in mit_ids:
                m_node = f"mitigation:{mid}"
                if m_node in self.graph:
                    self._add_edge(
                        m_node,
                        t_node,
                        relation="MITIGATES",
                        evidence_ref="curated_phase8_matrix",
                        source_name="MITRE ATT&CK Mapping (curated)",
                        confidence_note="curated_defensive_mapping_verify_in_source",
                    )

    def ingest_event_and_incident(
        self,
        incident: CandidateIncident,
        events_by_id: dict[str, dict[str, object]],
    ) -> None:
        """Add correlated incident cluster, member events, non-ambiguous entities & hypothesis ATT&CK links."""
        inc_id = incident.incident_id
        self._add_node(
            inc_id,
            "incident",
            status=incident.status,
            rule_id=incident.rule_id,
            event_count=incident.event_count,
            predicted_classes=incident.predicted_classes,
            capture_session=incident.capture_session,
            max_anomaly_score=incident.max_anomaly_score,
        )
        if incident.capture_session:
            s_node = f"session:{incident.capture_session}"
            self._add_node(s_node, "session", label=incident.capture_session)
            self._add_edge(
                inc_id,
                s_node,
                relation="OCCURRED_IN_SESSION",
                evidence_ref=inc_id,
                source_name="correlation_engine",
                confidence_note="deterministic_session_field",
            )

        for eid in incident.event_ids:
            ev = events_by_id.get(eid, {"event_id": eid})
            ev_node = f"event:{eid}"
            self._add_node(
                ev_node,
                "event",
                predicted_class=ev.get("predicted_class"),
                anomaly_score=ev.get("anomaly_score"),
                is_anomalous=ev.get("is_anomalous"),
                row_index=ev.get("row_index"),
            )
            self._add_edge(
                inc_id,
                ev_node,
                relation="CONTAINS_EVENT",
                evidence_ref=incident.rule_id,
                source_name="correlation_engine",
                confidence_note=incident.confidence_note,
            )
            # Optional IP / domain entities only when actually present in telemetry!
            if ev.get("src_ip"):
                ip_ent = resolve_ip(str(ev["src_ip"]))
                if ip_ent:
                    self._add_node(ip_ent.node_id, ip_ent.entity_type, label=ip_ent.canonical_value, is_ambiguous=ip_ent.is_ambiguous)
                    self._add_edge(
                        ev_node,
                        ip_ent.node_id,
                        relation="OBSERVED_IP",
                        evidence_ref=eid,
                        source_name="telemetry",
                        confidence_note="observed_source_field",
                    )
            if ev.get("domain"):
                dom_ent = resolve_domain(str(ev["domain"]))
                if dom_ent:
                    self._add_node(dom_ent.node_id, dom_ent.entity_type, label=dom_ent.canonical_value)
                    self._add_edge(
                        ev_node,
                        dom_ent.node_id,
                        relation="REFERENCED_DOMAIN",
                        evidence_ref=eid,
                        source_name="telemetry",
                        confidence_note="observed_source_field",
                    )

        # Record non-ambiguous destination ports observed in the incident (flag common ports explicitly).
        for port in incident.destination_ports:
            p_ent = resolve_port(port)
            if p_ent:
                self._add_node(
                    p_ent.node_id,
                    p_ent.entity_type,
                    label=p_ent.canonical_value,
                    is_ambiguous=p_ent.is_ambiguous,
                )
                self._add_edge(
                    inc_id,
                    p_ent.node_id,
                    relation="TARGETS_PORT",
                    evidence_ref=inc_id,
                    source_name="telemetry",
                    confidence_note=(
                        "high_fanout_common_port_not_correlation_key"
                        if p_ent.is_ambiguous
                        else "observed_destination_port"
                    ),
                )

        # Hypothesis-labelled ATT&CK links (NEVER claimed as confirmed attribution!).
        for cls_name in incident.predicted_classes:
            for tech_id in THREAT_FAMILY_TO_ATTACK_HYPOTHESIS.get(cls_name, ()):
                t_node = f"technique:{tech_id}"
                if t_node in self.graph:
                    self._add_edge(
                        inc_id,
                        t_node,
                        relation="HYPOTHESISED_TECHNIQUE",
                        evidence_ref=f"classifier_family:{cls_name}",
                        source_name="phase8_taxonomy_hypothesis",
                        confidence_note="curated_taxonomy_mapping_not_confirmed_attribution",
                    )

    def get_incident_context(self, incident_id: str) -> dict[str, object]:
        """Traverse incident -> hypothesised techniques -> mitigations & linked docs."""
        if incident_id not in self.graph:
            return {"incident_id": incident_id, "found": False}
        techniques: list[str] = []
        mitigations: set[str] = set()
        events: list[str] = []
        ports: list[dict[str, object]] = []

        for _, dst, data in self.graph.out_edges(incident_id, data=True):
            rel = data.get("relation")
            if rel == "HYPOTHESISED_TECHNIQUE":
                techniques.append(dst)
                # Traverse incoming MITIGATES edges onto this technique or its parent.
                parents = [dst] + [
                    p_dst
                    for _, p_dst, p_data in self.graph.out_edges(dst, data=True)
                    if p_data.get("relation") == "SUBTECHNIQUE_OF"
                ]
                for target_t in parents:
                    for src_m, _, m_data in self.graph.in_edges(target_t, data=True):
                        if m_data.get("relation") == "MITIGATES":
                            mitigations.add(src_m)
            elif rel == "CONTAINS_EVENT":
                events.append(dst)
            elif rel == "TARGETS_PORT":
                ports.append({"node": dst, "is_ambiguous": bool(self.graph.nodes[dst].get("is_ambiguous"))})

        return {
            "incident_id": incident_id,
            "found": True,
            "event_count": len(events),
            "sample_events": events[:5],
            "ports": ports,
            "hypothesised_techniques": sorted(set(techniques)),
            "candidate_mitigations": sorted(mitigations),
        }

    def summary_stats(self) -> dict[str, object]:
        node_types = Counter(str(data.get("entity_type", "unknown")) for _, data in self.graph.nodes(data=True))
        edge_types = Counter(str(data.get("relation", "unknown")) for _, _, data in self.graph.edges(data=True))
        return {
            "node_count": int(self.graph.number_of_nodes()),
            "edge_count": int(self.graph.number_of_edges()),
            "node_types": dict(node_types),
            "edge_types": dict(edge_types),
        }

    def export_json(self, output_path: Path) -> Path:
        """Persist graph snapshot cleanly as node-link JSON."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = nx.node_link_data(self.graph, edges="links")
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return output_path
