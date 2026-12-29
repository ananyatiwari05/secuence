"""Unit & false-positive/ambiguity tests for Phase 8 correlation & knowledge graph."""

from __future__ import annotations

import unittest

from correlation_engine.entity_resolution.resolver import (
    resolve_domain,
    resolve_ip,
    resolve_port,
    resolve_product,
    resolve_security_id,
)
from correlation_engine.event_correlation.correlator import correlate_events
from correlation_engine.knowledge_graph.graph_builder import SecuenceKnowledgeGraph


class TestPhase8KG(unittest.TestCase):
    def test_entity_resolution_and_ambiguity_flags(self) -> None:
        self.assertTrue(resolve_ip("127.0.0.1").is_ambiguous)
        self.assertFalse(resolve_ip("198.51.100.10").is_ambiguous)
        self.assertIsNone(resolve_ip("not-an-ip"))

        self.assertEqual(resolve_domain("https://Example.COM/path").node_id, "domain:example.com")
        self.assertIsNone(resolve_domain("invalid domain"))

        # Common ports 80/443/53 flagged ambiguous so they don't chain unrelated events.
        self.assertTrue(resolve_port(443).is_ambiguous)
        self.assertFalse(resolve_port(2222).is_ambiguous)

        self.assertEqual(resolve_security_id("cve-2026-156442").node_id, "vuln:CVE-2026-156442")
        self.assertEqual(resolve_security_id("T1498.001").node_id, "technique:T1498.001")
        self.assertEqual(resolve_product("Log4Shell").canonical_value, "Apache Log4j")
        self.assertTrue(resolve_product("TotallyUnknownApp").is_ambiguous)

    def test_correlator_splits_distant_bursts_and_skips_loopback(self) -> None:
        events = [
            {"event_id": "e1", "capture_session": "s1", "row_index": 10, "predicted_class": "DoS", "is_malicious_pred": True, "src_ip": "127.0.0.1", "destination_port": 80},
            {"event_id": "e2", "capture_session": "s1", "row_index": 20, "predicted_class": "DoS", "is_malicious_pred": True, "src_ip": "127.0.0.1", "destination_port": 80},
            # Large gap > max_row_gap must NOT falsely merge into the first cluster!
            {"event_id": "e3", "capture_session": "s1", "row_index": 2000, "predicted_class": "DoS", "is_malicious_pred": True, "src_ip": "127.0.0.1", "destination_port": 80},
            # Benign non-anomalous event must be excluded from candidate incidents.
            {"event_id": "e4", "capture_session": "s1", "row_index": 25, "predicted_class": "BENIGN", "is_malicious_pred": False, "is_anomalous": False},
        ]
        incidents, stats = correlate_events(events, max_row_gap=500, only_suspicious=True)
        self.assertEqual(len(incidents), 2)
        self.assertEqual(stats["suspicious_events"], 3)
        self.assertEqual(stats["skipped_ambiguous_ip_links"], 3)
        self.assertGreater(stats["alert_reduction_ratio"], 0.0)

    def test_kg_distinguishes_primary_vs_prose_cve_and_traverses_mitigations(self) -> None:
        kg = SecuenceKnowledgeGraph()
        kg.ingest_threat_intel_record(
            {
                "document_id": "cisa_kev:CVE-2026-1000",
                "doc_type": "kev_advisory",
                "title": "CVE-2026-1000",
                "source_name": "CISA KEV",
                "source_url": "https://nvd.nist.gov/vuln/detail/CVE-2026-1000",
                "primary_cve_ids": ["CVE-2026-1000"],
                "primary_attack_ids": [],
                "primary_mitigation_ids": [],
                "extracted_entities": {"cve_ids": ["CVE-2026-1000", "CVE-2025-9999"], "cwe_ids": ["CWE-89"], "products_canonical": []},
            }
        )
        kg.ingest_threat_intel_record(
            {
                "document_id": "mitre_attack:T1498.001",
                "doc_type": "attack_technique",
                "title": "T1498.001: Direct Network Flood",
                "source_name": "MITRE ATT&CK",
                "source_url": "https://attack.mitre.org/techniques/T1498/001/",
                "primary_cve_ids": [],
                "primary_attack_ids": ["T1498.001"],
                "primary_mitigation_ids": [],
                "extracted_entities": {},
            }
        )
        kg.ingest_threat_intel_record(
            {
                "document_id": "mitre_mitigation:M1037",
                "doc_type": "attack_mitigation",
                "title": "M1037: Filter Network Traffic",
                "source_name": "MITRE ATT&CK",
                "source_url": "https://attack.mitre.org/mitigations/M1037/",
                "primary_cve_ids": [],
                "primary_attack_ids": [],
                "primary_mitigation_ids": ["M1037"],
                "extracted_entities": {},
            }
        )
        kg.link_curated_mitigations()

        # Verify primary subject vs prose mention edge roles differ!
        primary_edge = list(kg.graph["cisa_kev:CVE-2026-1000"]["vuln:CVE-2026-1000"].values())[0]
        prose_edge = list(kg.graph["cisa_kev:CVE-2026-1000"]["vuln:CVE-2025-9999"].values())[0]
        self.assertEqual(primary_edge["relation"], "DESCRIBES_VULNERABILITY")
        self.assertEqual(prose_edge["relation"], "MENTIONS_VULNERABILITY")

        # Verify incident -> subtechnique -> parent technique -> mitigation traversal.
        events = [{"event_id": "ev1", "capture_session": "s_ddos", "row_index": 1, "predicted_class": "DDoS", "is_malicious_pred": True, "destination_port": 80}]
        incidents, _ = correlate_events(events)
        kg.ingest_event_and_incident(incidents[0], {"ev1": events[0]})
        ctx = kg.get_incident_context(incidents[0].incident_id)
        self.assertTrue(ctx["found"])
        self.assertIn("technique:T1498.001", ctx["hypothesised_techniques"])
        self.assertIn("mitigation:M1037", ctx["candidate_mitigations"])
        self.assertTrue(ctx["ports"][0]["is_ambiguous"])


if __name__ == "__main__":
    unittest.main()
