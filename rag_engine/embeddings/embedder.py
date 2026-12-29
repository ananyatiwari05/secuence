"""Documented dense embedding wrapper (Sentence Transformers default + deterministic test stub)."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np


class BaseEmbedder(ABC):
    """Swappable dense vector encoder returning L2-normalised float32 arrays."""

    model_name: str
    dimension: int

    @abstractmethod
    def embed_texts(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        """Encode list of texts -> (len(texts), dimension) L2-normalised float32 matrix."""


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local-first Sentence Transformers bi-encoder (default: all-MiniLM-L6-v2, 384-dim)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        if hasattr(self._model, "get_embedding_dimension"):
            self.dimension = int(self._model.get_embedding_dimension())
        else:
            self.dimension = int(self._model.get_sentence_embedding_dimension())

    def embed_texts(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


class DeterministicHashEmbedder(BaseEmbedder):
    """Offline, zero-download bag-of-hash embedder strictly for fast unit tests.

    NEVER used for reported RAG benchmarks.
    """

    def __init__(self, dimension: int = 64) -> None:
        self.model_name = f"deterministic-hash-{dimension}d-test-only"
        self.dimension = dimension

    def embed_texts(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        mat = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in text.lower().split():
                h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
                mat[i, h % self.dimension] += 1.0
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0:
                mat[i] /= norm
        return mat
