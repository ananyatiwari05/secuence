"""Unit tests for Phase 4 NLP threat-intelligence engine."""

from __future__ import annotations

import unittest

from nlp_engine.document_classification.classifier import evaluate_doc_classifiers
from nlp_engine.entity_extraction.extractor import compute_extraction_prf, extract_entities
from nlp_engine.preprocessing.text_cleaner import clean_security_text
from nlp_engine.semantic_analysis.normalizer import (
    canonicalize_product,
    normalize_identifier,
    parent_attack_technique,
)
from nlp_engine.semantic_analysis.similarity import ThreatSimilarityIndex


class TestPhase4NLP(unittest.TestCase):
    def test_clean_security_text_preserves_ids(self) -> None:
        raw = "<p>See [CVE-2021-44228](https://nvd.nist.gov) &amp; <code>T1498.001</code> (Citation: MITRE 2023).</p>"
        cleaned = clean_security_text(raw)
        self.assertIn("CVE-2021-44228", cleaned)
        self.assertIn("T1498.001", cleaned)
        self.assertNotIn("<p>", cleaned)
        self.assertNotIn("Citation:", cleaned)

    def test_extract_entities_and_uncertainty_flag(self) -> None:
        text = (
            "Exploitation of cve-2021-44228 (CWE-502) in log4j and spring causes "
            "remote code execution on Linux. Related to T1190 and M1050."
        )
        ents = extract_entities(text)
        self.assertEqual(ents["cve_ids"], ["CVE-2021-44228"])
        self.assertEqual(ents["cwe_ids"], ["CWE-502"])
        self.assertEqual(ents["attack_technique_ids"], ["T1190"])
        self.assertEqual(ents["mitigation_ids"], ["M1050"])
        self.assertIn("Apache Log4j", ents["products_canonical"])
        self.assertIn("remote_code_execution", ents["vulnerability_types"])
        self.assertIn("Linux", ents["platforms"])
        # 'spring' is flagged ambiguous rather than silently treated as certain.
        self.assertTrue(any(u["surface"] == "spring" for u in ents["uncertain_entities"]))

        # Word boundary prevents matching 'spring' inside 'offspring'.
        clean_word = extract_entities("Normal offspring process behaviour.")
        self.assertNotIn("Spring Framework", clean_word["products_canonical"])

    def test_normalizer_and_prf(self) -> None:
        self.assertEqual(normalize_identifier(" cve\u20132024\u201312345 "), "CVE-2024-12345")
        self.assertIsNone(normalize_identifier("not-an-id"))
        self.assertEqual(parent_attack_technique("T1498.001"), "T1498")
        self.assertEqual(canonicalize_product("Log4Shell"), ("Apache Log4j", True))
        self.assertEqual(canonicalize_product("UnknownApp"), ("UnknownApp", False))

        prf = compute_extraction_prf(["CVE-2024-0001", "CVE-2024-0002"], ["CVE-2024-0001"])
        self.assertEqual(prf["tp"], 1)
        self.assertEqual(prf["fp"], 1)
        self.assertEqual(prf["fn"], 0)
        self.assertEqual(prf["precision"], 0.5)
        self.assertEqual(prf["recall"], 1.0)

    def test_classifier_and_similarity_index(self) -> None:
        texts = [
            "CVE-2024-0001 denial of service buffer overflow vulnerability patch required",
            "CVE-2024-0002 remote code execution heap overflow flaw apply updates",
            "CVE-2024-0003 sql injection authentication bypass advisory",
            "CVE-2024-0004 cross-site scripting flaw update immediately",
            "MITRE ATT&CK technique T1498 network denial of service flood",
            "MITRE ATT&CK technique T1110 brute force password guessing",
            "MITRE ATT&CK technique T1046 network service discovery scanning",
            "MITRE ATT&CK technique T1190 exploit public-facing application",
        ] * 3
        labels = (["cve_record"] * 4 + ["attack_technique"] * 4) * 3
        res = evaluate_doc_classifiers(texts, labels, test_size=0.25, seed=42)
        self.assertEqual(res["classes"], ["attack_technique", "cve_record"])
        self.assertGreaterEqual(res["models"]["logistic_regression"]["macro_f1"], 0.9)

        idx = ThreatSimilarityIndex(["d1", "d2"], [texts[4], texts[5]], ["DoS", "BruteForce"])
        hits = idx.query("password guessing brute force login", top_k=1)
        self.assertEqual(hits[0]["document_id"], "d2")


if __name__ == "__main__":
    unittest.main()
