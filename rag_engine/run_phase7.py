"""Phase 7 benchmark runner comparing Dense vs BM25 vs Hybrid (RRF) vs Hybrid+Reranker."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rag_engine.embeddings.embedder import SentenceTransformerEmbedder
from rag_engine.generation.context_builder import build_grounded_context
from rag_engine.reranking.cross_encoder import SentenceTransformerCrossEncoder
from rag_engine.retrieval.bm25_retriever import BM25Retriever
from rag_engine.retrieval.dense_retriever import DenseRetriever, evaluate_retrieval_hits
from rag_engine.retrieval.eval_set import CURATED_RAG_EVAL_SET
from rag_engine.retrieval.hybrid_retriever import HybridRetriever
from rag_engine.vector_store.qdrant_store import QdrantVectorStore


def _load_chunks_jsonl(path: Path) -> list[dict[str, object]]:
    payloads: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                payloads.append(json.loads(line))
    return payloads


def main() -> None:
    parser = argparse.ArgumentParser(description="SECUENCE Phase 7 Hybrid RAG Benchmark")
    parser.add_argument("--chunks-jsonl", type=Path, default=Path("datasets/threat_intel/processed/chunks.jsonl"))
    parser.add_argument("--qdrant-path", type=Path, default=Path("qdrant_storage"))
    parser.add_argument("--results-json", type=Path, default=Path("experiments/rag_phase7_results.json"))
    parser.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args()

    t0 = time.perf_counter()
    chunk_payloads = _load_chunks_jsonl(args.chunks_jsonl)
    embedder = SentenceTransformerEmbedder(args.embed_model)
    store = QdrantVectorStore(
        collection_name="secuence_threat_intel",
        vector_size=embedder.dimension,
        storage_path=args.qdrant_path,
    )
    dense = DenseRetriever(embedder, store)
    bm25 = BM25Retriever(chunk_payloads)
    reranker = SentenceTransformerCrossEncoder(args.rerank_model)
    hybrid = HybridRetriever(dense, bm25, reranker=reranker, rrf_k=args.rrf_k, exact_id_bm25_boost=2.0)

    queries = list(CURATED_RAG_EVAL_SET)

    dense_eval = evaluate_retrieval_hits(
        queries,
        lambda q, k: dense.retrieve(
            q.query,
            top_k=k,
            doc_types=list(q.doc_types_filter) if q.doc_types_filter else None,
        ),
    )
    bm25_eval = evaluate_retrieval_hits(
        queries,
        lambda q, k: bm25.retrieve(
            q.query,
            top_k=k,
            doc_types=list(q.doc_types_filter) if q.doc_types_filter else None,
        ),
    )
    hybrid_eval = evaluate_retrieval_hits(
        queries,
        lambda q, k: hybrid.retrieve(
            q.query,
            top_k=k,
            candidate_k=25,
            use_reranker=False,
            doc_types=list(q.doc_types_filter) if q.doc_types_filter else None,
        ),
    )
    hybrid_rerank_eval = evaluate_retrieval_hits(
        queries,
        lambda q, k: hybrid.retrieve(
            q.query,
            top_k=k,
            candidate_k=25,
            use_reranker=True,
            doc_types=list(q.doc_types_filter) if q.doc_types_filter else None,
        ),
    )

    # Demonstrate context budgeting + exact-ID abstention check on neg_01 & para_02.
    neg_q = next(q for q in queries if q.query_id == "neg_01")
    neg_hits, _ = hybrid.retrieve(neg_q.query, top_k=5, use_reranker=True)
    neg_ctx = build_grounded_context(neg_q.query, neg_hits, max_tokens=700)

    para_q = next(q for q in queries if q.query_id == "para_02")
    para_hits, _ = hybrid.retrieve(para_q.query, top_k=8, use_reranker=True)
    para_ctx = build_grounded_context(para_q.query, para_hits, max_tokens=700)

    # Verify exact-ID lookup + context flag on a real CVE too.
    real_q = next(q for q in queries if q.query_id == "exact_01")
    real_hits, _ = hybrid.retrieve(real_q.query, top_k=5, use_reranker=True)
    real_ctx = build_grounded_context(real_q.query, real_hits, max_tokens=700)

    store.close()

    # Collect concrete failures (rank is None or > 3) from the best pipeline for honest analysis.
    failure_cases = [
        item
        for item in hybrid_rerank_eval["per_query_details"]
        if item["expected_parent_ids"] and (item["first_relevant_parent_rank"] is None or item["first_relevant_parent_rank"] > 3)
    ]

    payload = {
        "experiment": "phase7_hybrid_rag_and_reranking",
        "embed_model": args.embed_model,
        "rerank_model": args.rerank_model,
        "rrf_k": args.rrf_k,
        "exact_id_bm25_boost": 2.0,
        "chunks_indexed": len(chunk_payloads),
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "comparisons": {
            "dense_only": dense_eval,
            "bm25_only": bm25_eval,
            "hybrid_rrf": hybrid_eval,
            "hybrid_rrf_reranked": hybrid_rerank_eval,
        },
        "context_builder_checks": {
            "negative_control_cve": {
                "query": neg_q.query,
                "unmatched_exact_ids": neg_ctx["unmatched_exact_ids"],
                "insufficient_exact_evidence": neg_ctx["insufficient_exact_evidence"],
            },
            "real_exact_cve": {
                "query": real_q.query,
                "unmatched_exact_ids": real_ctx["unmatched_exact_ids"],
                "insufficient_exact_evidence": real_ctx["insufficient_exact_evidence"],
                "selected_count": real_ctx["selected_count"],
                "tokens_est_used": real_ctx["tokens_est_used"],
            },
            "paraphrased_budget_check": {
                "query": para_q.query,
                "selected_count": para_ctx["selected_count"],
                "tokens_est_used": para_ctx["tokens_est_used"],
                "max_tokens": para_ctx["max_tokens"],
                "dropped_duplicates": para_ctx["dropped_duplicates"],
                "dropped_for_budget": para_ctx["dropped_for_budget"],
            },
        },
        "failure_cases_hybrid_reranked": failure_cases,
    }
    args.results_json.parent.mkdir(parents=True, exist_ok=True)
    args.results_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    summary = {
        name: {
            "recall_at_k": res["recall_at_k"],
            "mrr": res["mrr"],
            "by_category": res["by_category"],
            "latency_ms": res["latency_ms"],
        }
        for name, res in payload["comparisons"].items()
    }
    print(json.dumps({"summary": summary, "context_checks": payload["context_builder_checks"], "failures": failure_cases}, indent=2))


if __name__ == "__main__":
    main()
