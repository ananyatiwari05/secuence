"""Hybrid Dense + BM25 retrieval using Reciprocal Rank Fusion (RRF) + optional reranking."""

from __future__ import annotations

import re
import time

from rag_engine.reranking.cross_encoder import BaseReranker
from rag_engine.retrieval.bm25_retriever import BM25Retriever
from rag_engine.retrieval.dense_retriever import DenseRetriever

_EXACT_ID_RE = re.compile(r"\b(?:CVE-\d{4}-\d{4,7}|CWE-\d{1,5}|T\d{4}(?:\.\d{3})?|M\d{4})\b", re.IGNORECASE)


def extract_query_exact_ids(query: str) -> list[str]:
    """Detect explicit technical IDs in a query (CVEs, CWEs, ATT&CK & Mitigation IDs)."""
    return sorted({m.group(0).upper() for m in _EXACT_ID_RE.finditer(query)})


def reciprocal_rank_fusion(
    dense_hits: list[dict[str, object]],
    bm25_hits: list[dict[str, object]],
    *,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[dict[str, object]]:
    """Fuse ranked lists using weighted Reciprocal Rank Fusion (RRF).

    score(d) = w_dense / (k + rank_dense(d)) + w_bm25 / (k + rank_bm25(d))

    RRF avoids fragile min-max normalisation across incomparable cosine vs BM25 scales.
    """
    merged: dict[str, dict[str, object]] = {}

    def _add(hits: list[dict[str, object]], source: str, weight: float) -> None:
        for rank_idx, hit in enumerate(hits, start=1):
            cid = str(hit["chunk_id"])
            entry = merged.get(cid)
            if entry is None:
                entry = dict(hit)
                entry["dense_rank"] = None
                entry["bm25_rank"] = None
                entry["dense_score"] = None
                entry["bm25_score"] = None
                entry["rrf_score"] = 0.0
                merged[cid] = entry
            entry["rrf_score"] = float(entry["rrf_score"]) + weight / float(rrf_k + rank_idx)
            if source == "dense":
                entry["dense_rank"] = rank_idx
                entry["dense_score"] = hit.get("score")
            else:
                entry["bm25_rank"] = rank_idx
                entry["bm25_score"] = hit.get("bm25_score", hit.get("score"))

    _add(dense_hits, "dense", dense_weight)
    _add(bm25_hits, "bm25", bm25_weight)

    fused = sorted(merged.values(), key=lambda x: float(x["rrf_score"]), reverse=True)
    for rank, item in enumerate(fused, start=1):
        item["rank"] = rank
        item["rrf_score"] = round(float(item["rrf_score"]), 6)
        item["score"] = item["rrf_score"]
    return fused


class HybridRetriever:
    """Combines Qdrant dense search + BM25 lexical search (+ optional Cross-Encoder)."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        *,
        reranker: BaseReranker | None = None,
        rrf_k: int = 60,
        exact_id_bm25_boost: float = 2.0,
    ) -> None:
        self.dense = dense_retriever
        self.bm25 = bm25_retriever
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.exact_id_bm25_boost = exact_id_bm25_boost

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        candidate_k: int = 25,
        use_reranker: bool = True,
        doc_types: list[str] | None = None,
        source_name: str | None = None,
        platform: str | None = None,
        cve_id: str | None = None,
        attack_id: str | None = None,
    ) -> tuple[list[dict[str, object]], float]:
        t0 = time.perf_counter()
        exact_ids = extract_query_exact_ids(query)
        # Boost BM25 fusion weight cleanly when the query contains explicit CVE/ATT&CK/M IDs.
        bm25_w = self.exact_id_bm25_boost if exact_ids else 1.0

        dense_hits, _ = self.dense.retrieve(
            query,
            top_k=candidate_k,
            doc_types=doc_types,
            source_name=source_name,
            platform=platform,
            cve_id=cve_id,
            attack_id=attack_id,
        )
        bm25_hits, _ = self.bm25.retrieve(
            query,
            top_k=candidate_k,
            doc_types=doc_types,
            source_name=source_name,
            platform=platform,
            cve_id=cve_id,
            attack_id=attack_id,
        )
        fused = reciprocal_rank_fusion(
            dense_hits,
            bm25_hits,
            rrf_k=self.rrf_k,
            dense_weight=1.0,
            bm25_weight=bm25_w,
        )

        # Keep exact ID matches pinned ahead of generic semantic reranking when an exact ID
        # literally occurs in the chunk payload so MS-MARCO cross-encoder can't demote a CVE ID!
        if self.reranker is not None and use_reranker:
            if exact_ids:
                exact_pinned: list[dict[str, object]] = []
                remaining: list[dict[str, object]] = []
                for item in fused[:candidate_k]:
                    meta = dict(item.get("metadata") or {})
                    primary_set = {
                        str(x).upper()
                        for key in ("primary_cve_ids", "primary_attack_ids", "primary_mitigation_ids")
                        for x in meta.get(key, [])
                    }
                    if primary_set & set(exact_ids):
                        exact_pinned.append(item)
                    else:
                        remaining.append(item)
                reranked_rest, _ = self.reranker.rerank(query, remaining, top_k=max(1, top_k))
                combined = exact_pinned + reranked_rest
                final_hits = combined[:top_k]
                for idx, item in enumerate(final_hits, start=1):
                    item["rank"] = idx
            else:
                final_hits, _ = self.reranker.rerank(query, fused[:candidate_k], top_k=top_k)
        else:
            final_hits = fused[:top_k]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return final_hits, round(latency_ms, 2)
