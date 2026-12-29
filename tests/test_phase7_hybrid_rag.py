"""Unit tests for Phase 7 BM25, RRF hybrid fusion, reranker, and context builder."""

from __future__ import annotations

import unittest

from rag_engine.embeddings.embedder import DeterministicHashEmbedder
from rag_engine.generation.context_builder import build_grounded_context
from rag_engine.reranking.cross_encoder import LexicalOverlapMockReranker
from rag_engine.retrieval.bm25_retriever import BM25Retriever, tokenize_security_lexical
from rag_engine.retrieval.dense_retriever import DenseRetriever
from rag_engine.retrieval.hybrid_retriever import (
    HybridRetriever,
    extract_query_exact_ids,
    reciprocal_rank_fusion,
)
from rag_engine.vector_store.qdrant_store import QdrantVectorStore
from rag_engine.chunking.chunker import DocumentChunk


def _make_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="chk_1",
            parent_document_id="cisa_kev:CVE-2026-156442",
            chunk_index=0,
            total_chunks=1,
            doc_type="kev_advisory",
            title="CVE-2026-156442: SQL Injection in Server",
            text="CVE-2026-156442 SQL injection vulnerability requiring urgent patch remediation.",
            word_count=9,
            source_name="CISA KEV",
            source_url="https://nvd.nist.gov/vuln/detail/CVE-2026-156442",
            publisher="CISA",
            published_at="2026-01-01",
            updated_at="2026-01-02",
            retrieved_at="2026-12-29T00:00:00Z",
            licence="Public Domain",
            source_version="2026.12",
            source_sha256="aaa",
            metadata={"primary_cve_ids": ["CVE-2026-156442"], "cve_ids": ["CVE-2026-156442"], "platforms": ["Linux"]},
        ),
        DocumentChunk(
            chunk_id="chk_2",
            parent_document_id="mitre_attack:T1498.001",
            chunk_index=0,
            total_chunks=1,
            doc_type="attack_technique",
            title="T1498.001: Direct Network Flood",
            text="MITRE ATT&CK T1498.001 volumetric traffic flood overwhelming network bandwidth availability.",
            word_count=10,
            source_name="MITRE ATT&CK",
            source_url="https://attack.mitre.org/techniques/T1498/001/",
            publisher="MITRE",
            published_at="2020-01-01",
            updated_at="2025-01-01",
            retrieved_at="2026-12-29T00:00:00Z",
            licence="Apache 2.0",
            source_version="1.0",
            source_sha256="bbb",
            metadata={"primary_attack_ids": ["T1498.001"], "attack_ids": ["T1498.001"], "platforms": ["Network"]},
        ),
        DocumentChunk(
            chunk_id="chk_3",
            parent_document_id="mitre_mitigation:M1037",
            chunk_index=0,
            total_chunks=1,
            doc_type="attack_mitigation",
            title="M1037: Filter Network Traffic",
            text="MITRE M1037 filter malicious firewall traffic to block network floods.",
            word_count=10,
            source_name="MITRE ATT&CK",
            source_url="https://attack.mitre.org/mitigations/M1037/",
            publisher="MITRE",
            published_at="2020-01-01",
            updated_at="2025-01-01",
            retrieved_at="2026-12-29T00:00:00Z",
            licence="Apache 2.0",
            source_version="1.0",
            source_sha256="ccc",
            metadata={"primary_mitigation_ids": ["M1037"], "mitigation_ids": ["M1037"], "platforms": ["Network"]},
        ),
    ]


class TestPhase7HybridRAG(unittest.TestCase):
    def test_lexical_tokenizer_and_exact_id_detection(self) -> None:
        toks = tokenize_security_lexical("Check CVE-2026-156442 and T1498.001 (M1037)!")
        self.assertIn("cve-2026-156442", toks)
        self.assertIn("t1498.001", toks)
        self.assertIn("m1037", toks)
        ids = extract_query_exact_ids("lookup cve-2026-156442 vs t1498.001")
        self.assertEqual(ids, ["CVE-2026-156442", "T1498.001"])

    def test_bm25_and_rrf_and_hybrid_reranker(self) -> None:
        chunks = _make_chunks()
        payloads = [c.to_payload() for c in chunks]
        bm25 = BM25Retriever(payloads)

        hits, _ = bm25.retrieve("CVE-2026-156442", top_k=2)
        self.assertEqual(hits[0]["parent_document_id"], "cisa_kev:CVE-2026-156442")

        # Metadata filter restricts BM25 results strictly.
        mit_hits, _ = bm25.retrieve("network traffic", top_k=3, doc_types=["attack_mitigation"])
        self.assertEqual(len(mit_hits), 1)
        self.assertEqual(mit_hits[0]["parent_document_id"], "mitre_mitigation:M1037")

        # RRF rewards items appearing near the top of both lists.
        fused = reciprocal_rank_fusion(
            [{"chunk_id": "a", "score": 0.9}, {"chunk_id": "b", "score": 0.8}],
            [{"chunk_id": "b", "bm25_score": 10.0}, {"chunk_id": "c", "bm25_score": 5.0}],
            rrf_k=60,
        )
        self.assertEqual(fused[0]["chunk_id"], "b")

        # End-to-end HybridRetriever with in-memory Qdrant + mock reranker.
        embedder = DeterministicHashEmbedder(dimension=64)
        store = QdrantVectorStore(collection_name="test_p7", vector_size=64, in_memory=True)
        store.recreate_collection()
        store.upsert_chunks(chunks, embedder.embed_texts([c.text for c in chunks]))
        hybrid = HybridRetriever(
            DenseRetriever(embedder, store),
            bm25,
            reranker=LexicalOverlapMockReranker(),
        )
        out, _ = hybrid.retrieve("T1498.001 flood", top_k=2, use_reranker=True)
        self.assertEqual(out[0]["parent_document_id"], "mitre_attack:T1498.001")
        store.close()

    def test_context_builder_dedup_budget_and_unmatched_exact_id(self) -> None:
        chunks = _make_chunks()
        p = chunks[0].to_payload()
        # Duplicate entry should be dropped cleanly.
        ctx = build_grounded_context("CVE-2026-156442", [p, p], max_tokens=500)
        self.assertEqual(ctx["selected_count"], 1)
        self.assertEqual(ctx["dropped_duplicates"], 1)
        self.assertFalse(ctx["insufficient_exact_evidence"])

        # Non-existent CVE must trigger insufficient_exact_evidence = True!
        miss_ctx = build_grounded_context("CVE-2099-9999999 overflow", [p], max_tokens=500)
        self.assertTrue(miss_ctx["insufficient_exact_evidence"])
        self.assertEqual(miss_ctx["unmatched_exact_ids"], ["CVE-2099-9999999"])


if __name__ == "__main__":
    unittest.main()
