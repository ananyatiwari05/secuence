"""Rebuildable Qdrant index manager (embedded local path or remote URL)."""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from rag_engine.chunking.chunker import DocumentChunk


def _chunk_id_to_uuid(chunk_id: str) -> str:
    """Convert string chunk_id deterministically into a valid Qdrant UUID."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"secuence::{chunk_id}"))


class QdrantVectorStore:
    """Thin, transparent wrapper around QdrantClient supporting cosine similarity + filters."""

    def __init__(
        self,
        *,
        collection_name: str = "secuence_threat_intel",
        vector_size: int = 384,
        storage_path: Path | None = None,
        url: str | None = None,
        in_memory: bool = False,
    ) -> None:
        self.collection_name = collection_name
        self.vector_size = vector_size
        if in_memory:
            self.client = QdrantClient(":memory:")
            self.mode = "in_memory"
        elif url:
            self.client = QdrantClient(url=url)
            self.mode = f"url:{url}"
        else:
            path = Path(storage_path or "qdrant_storage")
            path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))
            self.mode = f"local_path:{path}"

    def recreate_collection(self) -> None:
        """Delete and recreate collection cleanly so indexes are always rebuildable."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
        )

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        vectors: np.ndarray,
        *,
        batch_size: int = 128,
    ) -> int:
        """Insert chunk vectors + full provenance payloads into Qdrant."""
        if len(chunks) != len(vectors):
            raise ValueError(f"Chunk count ({len(chunks)}) != vector count ({len(vectors)}).")
        if vectors.shape[1] != self.vector_size:
            raise ValueError(f"Vector dim ({vectors.shape[1]}) != collection dim ({self.vector_size}).")

        total = 0
        for start in range(0, len(chunks), batch_size):
            end = min(len(chunks), start + batch_size)
            points = [
                PointStruct(
                    id=_chunk_id_to_uuid(chunks[i].chunk_id),
                    vector=vectors[i].tolist(),
                    payload=chunks[i].to_payload(),
                )
                for i in range(start, end)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)
            total += len(points)
        return total

    def count(self) -> int:
        return int(self.client.count(collection_name=self.collection_name).count)

    @staticmethod
    def build_filter(
        *,
        doc_types: list[str] | None = None,
        source_name: str | None = None,
        platform: str | None = None,
        cve_id: str | None = None,
        attack_id: str | None = None,
    ) -> Filter | None:
        """Build Qdrant payload filter for structured metadata scoping."""
        conditions: list[FieldCondition] = []
        if doc_types:
            conditions.append(FieldCondition(key="doc_type", match=MatchAny(any=doc_types)))
        if source_name:
            conditions.append(FieldCondition(key="source_name", match=MatchValue(value=source_name)))
        if platform:
            conditions.append(FieldCondition(key="metadata.platforms", match=MatchAny(any=[platform])))
        if cve_id:
            conditions.append(FieldCondition(key="metadata.cve_ids", match=MatchAny(any=[cve_id.upper()])))
        if attack_id:
            conditions.append(FieldCondition(key="metadata.attack_ids", match=MatchAny(any=[attack_id.upper()])))
        return Filter(must=conditions) if conditions else None

    def search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 5,
        query_filter: Filter | None = None,
    ) -> list[dict[str, object]]:
        """Query top-K nearest chunks returning score and full provenance payload."""
        vec = np.asarray(query_vector, dtype=np.float32).ravel().tolist()
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=vec,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
            hits = response.points
        else:
            hits = self.client.search(
                collection_name=self.collection_name,
                query_vector=vec,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
        results: list[dict[str, object]] = []
        for rank, hit in enumerate(hits, start=1):
            payload = dict(hit.payload or {})
            results.append(
                {
                    "rank": rank,
                    "score": round(float(hit.score), 6),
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
        return results

    def close(self) -> None:
        if hasattr(self.client, "close"):
            self.client.close()
