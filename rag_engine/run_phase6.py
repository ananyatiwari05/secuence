"""End-to-end Phase 6 Foundational RAG runner: ingest, chunk, embed, index Qdrant, eval."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rag_engine.chunking.chunker import chunk_corpus
from rag_engine.embeddings.embedder import BaseEmbedder, SentenceTransformerEmbedder
from rag_engine.ingestion.corpus_ingestor import ingest_full_rag_corpus
from rag_engine.retrieval.dense_retriever import DenseRetriever, evaluate_retrieval_hits
from rag_engine.retrieval.eval_set import CURATED_RAG_EVAL_SET
from rag_engine.vector_store.qdrant_store import QdrantVectorStore


def save_chunks_jsonl(chunks, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for chk in chunks:
            fh.write(json.dumps(chk.to_payload(), ensure_ascii=False) + "\n")
    return output_path


def run_phase6(
    *,
    raw_dir: Path,
    chunks_out: Path,
    qdrant_path: Path,
    results_json: Path,
    embedder: BaseEmbedder,
    max_kev: int = 500,
    max_words: int = 180,
    overlap_words: int = 35,
) -> dict[str, object]:
    t0 = time.perf_counter()
    records = ingest_full_rag_corpus(
        raw_dir,
        max_kev=max_kev,
        max_techniques=None,
        max_mitigations=None,
        output_jsonl=raw_dir.parent / "processed" / "rag_corpus_full.jsonl",
    )
    chunks = chunk_corpus(records, max_words=max_words, overlap_words=overlap_words)
    save_chunks_jsonl(chunks, chunks_out)

    t_emb = time.perf_counter()
    vectors = embedder.embed_texts([c.text for c in chunks], batch_size=64)
    embed_sec = round(time.perf_counter() - t_emb, 2)

    t_idx = time.perf_counter()
    store = QdrantVectorStore(
        collection_name="secuence_threat_intel",
        vector_size=embedder.dimension,
        storage_path=qdrant_path,
    )
    store.recreate_collection()
    indexed_count = store.upsert_chunks(chunks, vectors)
    index_sec = round(time.perf_counter() - t_idx, 2)

    retriever = DenseRetriever(embedder, store)
    eval_metrics = evaluate_retrieval_hits(
        list(CURATED_RAG_EVAL_SET),
        lambda q, k: retriever.retrieve(
            q.query,
            top_k=k,
            doc_types=list(q.doc_types_filter) if q.doc_types_filter else None,
        ),
    )

    # Verify metadata filter isolation works cleanly (e.g., attack_mitigation only).
    mit_hits, _ = retriever.retrieve("block malicious traffic", top_k=3, doc_types=["attack_mitigation"])
    filter_ok = all(h["doc_type"] == "attack_mitigation" for h in mit_hits) and len(mit_hits) > 0

    store.close()

    doc_type_counts: dict[str, int] = {}
    for r in records:
        dt = str(r["doc_type"])
        doc_type_counts[dt] = doc_type_counts.get(dt, 0) + 1

    payload: dict[str, object] = {
        "experiment": "phase6_foundational_dense_rag",
        "embedding_model": embedder.model_name,
        "vector_dimension": embedder.dimension,
        "similarity_metric": "COSINE",
        "qdrant_mode": f"local_path:{qdrant_path}",
        "chunk_config": {"max_words": max_words, "overlap_words": overlap_words},
        "documents_ingested": len(records),
        "doc_type_counts": doc_type_counts,
        "chunks_created": len(chunks),
        "chunks_indexed_qdrant": indexed_count,
        "embed_seconds": embed_sec,
        "index_seconds": index_sec,
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "metadata_filter_verified": filter_ok,
        "dense_baseline_eval": eval_metrics,
    }
    results_json.parent.mkdir(parents=True, exist_ok=True)
    results_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="SECUENCE Phase 6 Foundational RAG Pipeline")
    parser.add_argument("--raw-dir", type=Path, default=Path("datasets/threat_intel/raw"))
    parser.add_argument("--chunks-out", type=Path, default=Path("datasets/threat_intel/processed/chunks.jsonl"))
    parser.add_argument("--qdrant-path", type=Path, default=Path("qdrant_storage"))
    parser.add_argument("--results-json", type=Path, default=Path("experiments/rag_phase6_results.json"))
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--max-kev", type=int, default=500)
    args = parser.parse_args()

    embedder = SentenceTransformerEmbedder(args.model)
    res = run_phase6(
        raw_dir=args.raw_dir,
        chunks_out=args.chunks_out,
        qdrant_path=args.qdrant_path,
        results_json=args.results_json,
        embedder=embedder,
        max_kev=args.max_kev,
    )
    print(json.dumps({
        "documents_ingested": res["documents_ingested"],
        "chunks_indexed": res["chunks_indexed_qdrant"],
        "recall_at_k": res["dense_baseline_eval"]["recall_at_k"],
        "mrr": res["dense_baseline_eval"]["mrr"],
        "by_category": res["dense_baseline_eval"]["by_category"],
        "latency_ms": res["dense_baseline_eval"]["latency_ms"],
        "metadata_filter_verified": res["metadata_filter_verified"],
        "total_runtime_seconds": res["total_runtime_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
