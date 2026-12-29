"""Bounded, deduplicated evidence context construction with exact-ID verification."""

from __future__ import annotations

import hashlib
import re

from rag_engine.retrieval.hybrid_retriever import extract_query_exact_ids

_NORM_SPACE_RE = re.compile(r"\s+")


def estimate_security_tokens(text: str) -> int:
    """Conservative token estimator (~3 chars/token for CVE/hash-heavy text)."""
    return max(1, (len(text) + 2) // 3)


def _text_fingerprint(text: str) -> str:
    norm = _NORM_SPACE_RE.sub(" ", text.lower().strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def build_grounded_context(
    query: str,
    retrieved_hits: list[dict[str, object]],
    *,
    max_tokens: int = 1200,
    max_chunks_per_parent: int = 2,
) -> dict[str, object]:
    """Assemble non-duplicative, budgeted evidence context preserving full citation IDs.

    Also explicitly checks whether every exact technical ID requested in `query`
    (e.g., `CVE-2099-9999999`) actually appears inside the retrieved evidence — flagging
    `unmatched_exact_ids` so Phase 9 never hallucinates non-existent records.
    """
    selected: list[dict[str, object]] = []
    seen_fingerprints: set[str] = set()
    parent_counts: dict[str, int] = {}
    used_tokens = 0
    dropped_duplicates = 0
    dropped_budget = 0

    for hit in retrieved_hits:
        text = str(hit.get("text", "")).strip()
        if not text:
            continue
        fp = _text_fingerprint(text)
        if fp in seen_fingerprints:
            dropped_duplicates += 1
            continue
        parent_id = str(hit.get("parent_document_id", ""))
        if parent_counts.get(parent_id, 0) >= max_chunks_per_parent:
            dropped_duplicates += 1
            continue

        chunk_tokens = estimate_security_tokens(text) + 24  # small citation header overhead
        if used_tokens + chunk_tokens > max_tokens:
            dropped_budget += 1
            continue

        seen_fingerprints.add(fp)
        parent_counts[parent_id] = parent_counts.get(parent_id, 0) + 1
        used_tokens += chunk_tokens
        selected.append(
            {
                "chunk_id": hit.get("chunk_id"),
                "parent_document_id": parent_id,
                "doc_type": hit.get("doc_type"),
                "title": hit.get("title"),
                "source_name": hit.get("source_name"),
                "source_url": hit.get("source_url"),
                "source_version": hit.get("source_version"),
                "rank": hit.get("rank"),
                "score": hit.get("score"),
                "text": text,
                "tokens_est": chunk_tokens,
            }
        )

    # Check exact-ID coverage directly against retrieved passage text + metadata.
    requested_ids = extract_query_exact_ids(query)
    present_text_upper = " ".join(
        f"{c.get('parent_document_id', '')} {c.get('title', '')} {c.get('text', '')}"
        for c in selected
    ).upper()
    unmatched_ids = [eid for eid in requested_ids if eid not in present_text_upper]

    # Format explicit citation-ready context block (to be wrapped as <untrusted_evidence>).
    blocks = [
        (
            f"[source_id={c['chunk_id']} | parent={c['parent_document_id']} | "
            f"source={c['source_name']} | url={c['source_url']}]\n{c['text']}"
        )
        for c in selected
    ]
    return {
        "context_text": "\n\n---\n\n".join(blocks),
        "selected_chunks": selected,
        "selected_count": len(selected),
        "tokens_est_used": used_tokens,
        "max_tokens": max_tokens,
        "dropped_duplicates": dropped_duplicates,
        "dropped_for_budget": dropped_budget,
        "requested_exact_ids": requested_ids,
        "unmatched_exact_ids": unmatched_ids,
        "insufficient_exact_evidence": len(unmatched_ids) > 0,
    }
