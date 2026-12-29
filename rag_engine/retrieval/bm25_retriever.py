"""Sparse lexical BM25 retriever preserving exact cybersecurity identifiers."""

from __future__ import annotations

import re
import time

import numpy as np
from rank_bm25 import BM25Okapi

# Keeps CVE-2026-156442, T1498.001, M1037, CWE-502, SHA-256 hex, and dotted domains intact.
_SEC_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._\-:/][a-z0-9]+)*", re.IGNORECASE)


def tokenize_security_lexical(text: str) -> list[str]:
    """Lowercase and tokenise text while keeping hyphenated/dotted security IDs whole."""
    if not text:
        return []
    tokens: list[str] = []
    for match in _SEC_TOKEN_RE.finditer(text.lower()):
        tok = match.group(0).strip("._-:/")
        if len(tok) >= 2:
            tokens.append(tok)
    return tokens


def _matches_filter(
    payload: dict[str, object],
    *,
    doc_types: list[str] | None = None,
    source_name: str | None = None,
    platform: str | None = None,
    cve_id: str | None = None,
    attack_id: str | None = None,
) -> bool:
    if doc_types and payload.get("doc_type") not in doc_types:
        return False
    if source_name and payload.get("source_name") != source_name:
        return False
    meta = dict(payload.get("metadata") or {})
    if platform and platform not in list(meta.get("platforms", [])):
        return False
    if cve_id and cve_id.upper() not in list(meta.get("cve_ids", [])):
        return False
    if attack_id and attack_id.upper() not in list(meta.get("attack_ids", [])):
        return False
    return True


class BM25Retriever:
    """In-memory BM25Okapi index over chunk payloads with metadata filtering."""

    def __init__(self, chunk_payloads: list[dict[str, object]]) -> None:
        if not chunk_payloads:
            raise ValueError("chunk_payloads must be non-empty.")
        self.payloads = list(chunk_payloads)
        self.tokenized_corpus = [
            tokenize_security_lexical(f"{p.get('title', '')} {p.get('text', '')}")
            for p in self.payloads
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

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
        q_tokens = tokenize_security_lexical(query)
        if not q_tokens:
            return [], round((time.perf_counter() - t0) * 1000.0, 2)

        scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)
        order = np.argsort(scores)[::-1]

        results: list[dict[str, object]] = []
        for idx in order:
            sc = float(scores[int(idx)])
            if sc <= 0.0:
                break
            payload = self.payloads[int(idx)]
            if not _matches_filter(
                payload,
                doc_types=doc_types,
                source_name=source_name,
                platform=platform,
                cve_id=cve_id,
                attack_id=attack_id,
            ):
                continue
            results.append(
                {
                    "rank": len(results) + 1,
                    "score": round(sc, 6),
                    "bm25_score": round(sc, 6),
                    "chunk_id": payload.get("chunk_id"),
                    "parent_document_id": payload.get("parent_document_id"),
                    "doc_type": payload.get("doc_type"),
                    "title": payload.get("title"),
                    "text": payload.get("text"),
                    "source_name": payload.get("source_name"),
                    "source_url": payload.get("source_url"),
                    "source_version": payload.get("source_version"),
                    "metadata": payload.get("metadata", {}),
                }
            )
            if len(results) >= top_k:
                break
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return results, round(latency_ms, 2)
