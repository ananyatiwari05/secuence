"""Parent-preserving, sentence/word-aware chunker for cybersecurity threat intelligence.

Design principles:
- Keep every chunk prefixed with the document title / primary identifier so a chunk
  never loses what CVE, ATT&CK technique, or product it describes when retrieved alone.
- Split long documents with configurable word target + overlap (default: 180 words,
  35-word overlap) so technical descriptions stay coherent inside embedding windows.
- Store parent_document_id, chunk_index, total_chunks, source_url, version, and entities
  on every chunk.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class DocumentChunk:
    """Single retrievable chunk linked back to its parent document and source."""

    chunk_id: str
    parent_document_id: str
    chunk_index: int
    total_chunks: int
    doc_type: str
    title: str
    text: str
    word_count: int
    source_name: str
    source_url: str
    publisher: str
    published_at: str | None
    updated_at: str | None
    retrieved_at: str
    licence: str
    source_version: str
    source_sha256: str
    metadata: dict[str, object] = field(default_factory=dict)

    def to_payload(self) -> dict[str, object]:
        """Return JSON-serialisable Qdrant payload dictionary."""
        return asdict(self)


def _stable_chunk_id(parent_id: str, chunk_index: int) -> str:
    digest = hashlib.sha256(f"{parent_id}::chunk::{chunk_index}".encode("utf-8")).hexdigest()[:16]
    return f"chk_{digest}"


def chunk_document_record(
    record: dict[str, object],
    *,
    max_words: int = 180,
    overlap_words: int = 35,
) -> list[DocumentChunk]:
    """Split one ingested threat-intel record into overlapping, context-anchored chunks."""
    if max_words <= 0:
        raise ValueError("max_words must be positive.")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be >= 0 and < max_words.")

    parent_id = str(record["document_id"])
    title = str(record["title"]).strip()
    body = str(record["clean_text"]).strip()
    if not body:
        return []

    words = body.split()
    header_prefix = f"[{title}] "

    if len(words) <= max_words:
        raw_slices = [words]
    else:
        raw_slices = []
        step = max_words - overlap_words
        start = 0
        while start < len(words):
            end = min(len(words), start + max_words)
            raw_slices.append(words[start:end])
            if end == len(words):
                break
            start += step

    ents = record.get("extracted_entities", {}) or {}
    meta: dict[str, object] = {
        "primary_cve_ids": list(record.get("primary_cve_ids", [])),
        "primary_attack_ids": list(record.get("primary_attack_ids", [])),
        "primary_mitigation_ids": list(record.get("primary_mitigation_ids", [])),
        "cve_ids": list(ents.get("cve_ids", [])),
        "cwe_ids": list(ents.get("cwe_ids", [])),
        "attack_ids": sorted(
            set(list(record.get("primary_attack_ids", [])) + list(ents.get("attack_technique_ids", [])))
        ),
        "mitigation_ids": sorted(
            set(list(record.get("primary_mitigation_ids", [])) + list(ents.get("mitigation_ids", [])))
        ),
        "platforms": list(ents.get("platforms", [])),
        "vulnerability_types": list(ents.get("vulnerability_types", [])),
        "products_canonical": list(ents.get("products_canonical", [])),
        "tactics": list((record.get("structured_metadata") or {}).get("tactics", [])),
    }

    chunks: list[DocumentChunk] = []
    total = len(raw_slices)
    for idx, word_slice in enumerate(raw_slices):
        slice_text = " ".join(word_slice)
        # Anchor continuation chunks with title so isolated chunks keep subject identity.
        anchored_text = slice_text if idx == 0 else f"{header_prefix}{slice_text}"
        chunks.append(
            DocumentChunk(
                chunk_id=_stable_chunk_id(parent_id, idx),
                parent_document_id=parent_id,
                chunk_index=idx,
                total_chunks=total,
                doc_type=str(record["doc_type"]),
                title=title,
                text=anchored_text,
                word_count=len(anchored_text.split()),
                source_name=str(record["source_name"]),
                source_url=str(record["source_url"]),
                publisher=str(record["publisher"]),
                published_at=record.get("published_at"),
                updated_at=record.get("updated_at"),
                retrieved_at=str(record["retrieved_at"]),
                licence=str(record["licence"]),
                source_version=str(record["source_version"]),
                source_sha256=str(record["source_sha256"]),
                metadata=meta,
            )
        )
    return chunks


def chunk_corpus(
    records: list[dict[str, object]],
    *,
    max_words: int = 180,
    overlap_words: int = 35,
) -> list[DocumentChunk]:
    """Chunk an entire corpus deterministically."""
    all_chunks: list[DocumentChunk] = []
    for rec in records:
        all_chunks.extend(chunk_document_record(rec, max_words=max_words, overlap_words=overlap_words))
    return all_chunks
