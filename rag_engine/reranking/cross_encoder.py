"""Cross-Encoder reranker (local-first MiniLM default + deterministic unit-test stub)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod


class BaseReranker(ABC):
    """Second-stage joint (query, passage) relevance scorer."""

    model_name: str

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[dict[str, object]],
        *,
        top_k: int = 10,
    ) -> tuple[list[dict[str, object]], float]:
        """Return candidates reordered by descending cross-encoder score + latency ms."""


class SentenceTransformerCrossEncoder(BaseReranker):
    """Local Cross-Encoder using sentence-transformers (~90 MB MiniLM default)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, object]],
        *,
        top_k: int = 10,
    ) -> tuple[list[dict[str, object]], float]:
        t0 = time.perf_counter()
        if not candidates:
            return [], 0.0
        pairs = [(query, f"{c.get('title', '')}. {c.get('text', '')}") for c in candidates]
        scores = self._model.predict(pairs, show_progress_bar=False)
        enriched = []
        for cand, sc in zip(candidates, scores):
            item = dict(cand)
            item["rerank_score"] = round(float(sc), 6)
            enriched.append(item)
        enriched.sort(key=lambda x: float(x["rerank_score"]), reverse=True)
        out = []
        for rank, item in enumerate(enriched[:top_k], start=1):
            item["rank"] = rank
            item["score"] = item["rerank_score"]
            out.append(item)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return out, round(latency_ms, 2)


class LexicalOverlapMockReranker(BaseReranker):
    """Offline test-only reranker scoring token overlap (never used for real benchmarks)."""

    model_name = "lexical-overlap-mock-test-only"

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, object]],
        *,
        top_k: int = 10,
    ) -> tuple[list[dict[str, object]], float]:
        t0 = time.perf_counter()
        q_set = set(query.lower().split())
        enriched = []
        for cand in candidates:
            t_set = set(f"{cand.get('title', '')} {cand.get('text', '')}".lower().split())
            overlap = len(q_set & t_set)
            item = dict(cand)
            item["rerank_score"] = float(overlap)
            enriched.append(item)
        enriched.sort(key=lambda x: float(x["rerank_score"]), reverse=True)
        out = []
        for rank, item in enumerate(enriched[:top_k], start=1):
            item["rank"] = rank
            item["score"] = item["rerank_score"]
            out.append(item)
        return out, round((time.perf_counter() - t0) * 1000.0, 2)
