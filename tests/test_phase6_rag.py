"""Unit tests for Phase 6 chunking, Qdrant storage, metadata filtering & retrieval eval."""

from __future__ import annotations

import unittest

from rag_engine.chunking.chunker import chunk_corpus, chunk_document_record
from rag_engine.embeddings.embedder import DeterministicHashEmbedder
from rag_engine.retrieval.dense_retriever import DenseRetriever, EvalQuery, evaluate_retrieval_hits


class TestPhase6RAG(unittest.TestCase):
    def _sample_records(self) -> list[dict[str, object]]:
        long_text = " ".join(f"network packet flood token_{i}" for i in range(250))
        return [
            {
                "document_id": "mitre_attack:T1498",
                "doc_type": "attack_technique",
                "title": "T1498: Network Denial of Service",
                "clean_text": long_text,
                "source_name": "MITRE ATT&CK Enterprise STIX",
                "source_url": "https://attack.mitre.org/techniques/T1498/",
                "publisher": "MITRE ATT&CK",
                "published_at": "2020-01-01",
                "updated_at": "2024-01-01",
                "retrieved_at": "2026-12-29T00:00:00Z",
                "licence": "Apache 2.0",
                "source_version": "1.0",
                "source_sha256": "abc123",
                "primary_cve_ids": [],
                "primary_attack_ids": ["T1498"],
                "primary_mitigation_ids": [],
                "structured_metadata": {"tactics": ["impact"]},
                "extracted_entities": {
                    "cve_ids": [],
                    "cwe_ids": [],
                    "attack_technique_ids": ["T1498"],
                    "mitigation_ids": [],
                    "platforms": ["Network"],
                    "vulnerability_types": ["denial_of_service"],
                    "products_canonical": [],
                },
            },
            {
                "document_id": "mitre_mitigation:M1037",
                "doc_type": "attack_mitigation",
                "title": "M1037: Filter Network Traffic",
                "clean_text": "Filter malicious firewall traffic to block denial of service floods.",
                "source_name": "MITRE ATT&CK Enterprise STIX",
                "source_url": "https://attack.mitre.org/mitigations/M1037/",
                "publisher": "MITRE ATT&CK",
                "published_at": "2020-01-01",
                "updated_at": "2024-01-01",
                "retrieved_at": "2026-12-29T00:00:00Z",
                "licence": "Apache 2.0",
                "source_version": "1.0",
                "source_sha256": "def456",
                "primary_cve_ids": [],
                "primary_attack_ids": [],
                "primary_mitigation_ids": ["M1037"],
                "structured_metadata": {},
                "extracted_entities": {
                    "cve_ids": [],
                    "cwe_ids": [],
                    "attack_technique_ids": [],
                    "mitigation_ids": ["M1037"],
                    "platforms": ["Network"],
                    "vulnerability_types": ["denial_of_service"],
                    "products_canonical": [],
                },
            },
        ]

    def test_chunking_preserves_parent_and_overlap(self) -> None:
        recs = self._sample_records()
        chunks = chunk_document_record(recs[0], max_words=100, overlap_words=20)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].parent_document_id, "mitre_attack:T1498")
        self.assertEqual(chunks[0].total_chunks, len(chunks))
        # Continuation chunk anchored with parent title prefix.
        self.assertTrue(chunks[1].text.startswith("[T1498: Network Denial of Service]"))

        # Validation guards.
        with self.assertRaises(ValueError):
            chunk_document_record(recs[0], max_words=50, overlap_words=50)

    def test_qdrant_in_memory_upsert_filter_and_eval(self) -> None:
        from rag_engine.vector_store.qdrant_store import QdrantVectorStore

        chunks = chunk_corpus(self._sample_records(), max_words=120, overlap_words=20)
        embedder = DeterministicHashEmbedder(dimension=64)
        vecs = embedder.embed_texts([c.text for c in chunks])

        store = QdrantVectorStore(collection_name="test_col", vector_size=64, in_memory=True)
        store.recreate_collection()
        self.assertEqual(store.upsert_chunks(chunks, vecs), len(chunks))
        self.assertEqual(store.count(), len(chunks))

        retriever = DenseRetriever(embedder, store)
        hits, lat = retriever.retrieve("firewall filter traffic", top_k=3, doc_types=["attack_mitigation"])
        self.assertGreaterEqual(lat, 0.0)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["parent_document_id"], "mitre_mitigation:M1037")

        metrics = evaluate_retrieval_hits(
            [
                EvalQuery(
                    query_id="q1",
                    category="mit",
                    query="firewall filter traffic",
                    expected_parent_ids=("mitre_mitigation:M1037",),
                    doc_types_filter=("attack_mitigation",),
                )
            ],
            lambda q, k: retriever.retrieve(q.query, top_k=k, doc_types=list(q.doc_types_filter)),
        )
        self.assertEqual(metrics["recall_at_k"]["recall@1"], 1.0)
        self.assertEqual(metrics["mrr"], 1.0)
        store.close()


if __name__ == "__main__":
    unittest.main()
