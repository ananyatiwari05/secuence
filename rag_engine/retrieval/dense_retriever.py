"""Dense semantic retrieval + Recall@K / MRR / latency benchmark helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from rag_engine.embeddings.embedder import BaseEmbedder
from rag_engine.vector_store.qdrant_store import QdrantVectorStore


@dataclass(frozen=True)
class EvalQuery:
    """Single curated query/evidence pair for reproducible RAG evaluation."""

    query_id: str
    category: str  # "paraphrased_attack" | "exact_id" | "defensive_mitigation" | "negative_out_of_scope"
    query: str
    expected_parent_ids: tuple[str, ...]
    doc_types_filter: tuple[str, ...] | None = None
    notes: str = ""


class DenseRetriever:
    """Bi-encoder dense retriever backed by QdrantVectorStore."""

    def __init__(self, embedder: BaseEmbedder, store: QdrantVectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        doc_types: list[str] | None = None,
        source_name: str | None = None,
        platform: str | None = None,
        cve_id: str | None = None,
        attack_id: str | None = None,
    ) -> tuple[list[dict[str, object]], float]:
        t0 = time.perf_counter()
        q_vec = self.embedder.embed_texts([query])[0]
        q_filter = self.store.build_filter(
            doc_types=doc_types,
            source_name=source_name,
            platform=platform,
            cve_id=cve_id,
            attack_id=attack_id,
        )
        hits = self.store.search(q_vec, top_k=top_k, query_filter=q_filter)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return hits, round(latency_ms, 2)


def evaluate_retrieval_hits(
    queries: list[EvalQuery],
    retrieve_fn,
    *,
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, object]:
    """Compute Recall@K, MRR, per-category metrics, and latency over curated queries."""
    max_k = max(ks)
    answerable = [q for q in queries if q.expected_parent_ids]
    recall_hits = {k: 0 for k in ks}
    mrr_sum = 0.0
    latencies: list[float] = []
    by_category: dict[str, dict[str, object]] = {}
    per_query_details: list[dict[str, object]] = []

    for q in queries:
        hits, lat_ms = retrieve_fn(q, max_k)
        latencies.append(lat_ms)
        # Deduplicate parent document IDs in ranked order so multiple chunks of same doc count once.
        seen_parents: list[str] = []
        for h in hits:
            pid = str(h.get("parent_document_id", ""))
            if pid and pid not in seen_parents:
                seen_parents.append(pid)

        expected_set = set(q.expected_parent_ids)
        first_rank = None
        if expected_set:
            for idx, pid in enumerate(seen_parents, start=1):
                if pid in expected_set:
                    first_rank = idx
                    break
            if first_rank is not None:
                mrr_sum += 1.0 / first_rank
            for k in ks:
                if first_rank is not None and first_rank <= k:
                    recall_hits[k] += 1

            cat_bucket = by_category.setdefault(
                q.category,
                {"count": 0, "mrr_sum": 0.0, **{f"hit@{k}": 0 for k in ks}},
            )
            cat_bucket["count"] += 1
            if first_rank is not None:
                cat_bucket["mrr_sum"] += 1.0 / first_rank
                for k in ks:
                    if first_rank <= k:
                        cat_bucket[f"hit@{k}"] += 1

        per_query_details.append(
            {
                "query_id": q.query_id,
                "category": q.category,
                "query": q.query,
                "expected_parent_ids": list(q.expected_parent_ids),
                "first_relevant_parent_rank": first_rank,
                "top_3_parents": seen_parents[:3],
                "top_1_score": hits[0]["score"] if hits else None,
                "latency_ms": lat_ms,
            }
        )

    n_ans = max(1, len(answerable))
    summary_cat = {}
    for cat, b in by_category.items():
        cnt = max(1, int(b["count"]))
        summary_cat[cat] = {
            "count": int(b["count"]),
            "mrr": round(float(b["mrr_sum"]) / cnt, 4),
            **{f"recall@{k}": round(float(b[f"hit@{k}"]) / cnt, 4) for k in ks},
        }

    return {
        "total_queries": len(queries),
        "answerable_queries": len(answerable),
        "recall_at_k": {f"recall@{k}": round(recall_hits[k] / n_ans, 4) for k in ks},
        "mrr": round(mrr_sum / n_ans, 4),
        "latency_ms": {
            "mean": round(float(np.mean(latencies)), 2) if latencies else 0.0,
            "p95": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
            "max": round(float(np.max(latencies)), 2) if latencies else 0.0,
        },
        "by_category": summary_cat,
        "per_query_details": per_query_details,
    }
