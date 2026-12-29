"""TF-IDF cosine similarity baseline for finding related threat-intel documents."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ThreatSimilarityIndex:
    """Transparent lexical/semantic baseline before Phase 6 Sentence Transformer vectors."""

    def __init__(self, doc_ids: list[str], texts: list[str], titles: list[str] | None = None) -> None:
        if len(doc_ids) != len(texts) or not doc_ids:
            raise ValueError("doc_ids and texts must be non-empty and equal length.")
        self.doc_ids = list(doc_ids)
        self.titles = list(titles) if titles is not None else list(doc_ids)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=15_000,
            sublinear_tf=True,
            stop_words="english",
            token_pattern=r"(?u)\b[A-Za-z0-9][A-Za-z0-9_.\-]{1,}\b",
        )
        self.matrix = self.vectorizer.fit_transform(texts)

    def query(self, query_text: str, *, top_k: int = 5, exclude_doc_id: str | None = None) -> list[dict[str, object]]:
        q_vec = self.vectorizer.transform([query_text])
        sims = cosine_similarity(q_vec, self.matrix).ravel()
        order = np.argsort(sims)[::-1]
        results: list[dict[str, object]] = []
        for idx in order:
            did = self.doc_ids[int(idx)]
            if exclude_doc_id is not None and did == exclude_doc_id:
                continue
            results.append(
                {
                    "document_id": did,
                    "title": self.titles[int(idx)],
                    "cosine_similarity": round(float(sims[int(idx)]), 4),
                }
            )
            if len(results) >= top_k:
                break
        return results
