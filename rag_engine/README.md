# `rag_engine/` — Threat Intelligence Hybrid RAG Pipeline

- **Status:** Phases 5–7 complete (**Milestone B reached** — Dense + BM25 + RRF hybrid fusion + Cross-Encoder reranking + grounded context builder benchmarked: `MRR=0.8958`, `Recall@3=1.0000`). Generation connects in Phase 9.
- **Primary Stack:** Qdrant, Sentence Transformers, BM25 (sparse lexical), Cross-Encoder reranking, API or local LLM
- **Blueprint Mapping:** Component E (Threat Intelligence RAG Engine — 12-step pipeline)

## Submodules

- `ingestion/` — Collecting supported threat-intel sources (MITRE ATT&CK, NVD, CVE, CISA KEV, docs, reports) with provenance
- `chunking/` — Structure-preserving chunking retaining description/product/impact/remediation links and parent-doc IDs
- `embeddings/` — Documented embedding model, vector dimensions, similarity metrics
- `vector_store/` — Qdrant indexing, metadata filtering, rebuildable index management
- `retrieval/` — Dense semantic retrieval + BM25 lexical retrieval + hybrid fusion (e.g., Reciprocal Rank Fusion)
- `reranking/` — Cross-Encoder reranking for candidate passage ordering
- `generation/` — Grounded generation using bounded, deduplicated context with source identifiers

## Guardrails

- Exact technical identifiers (CVEs, hashes, domains, error strings) require lexical search — dense retrieval alone is insufficient.
- Evaluate Recall@K, MRR, context relevance, faithfulness, citation correctness, and latency against a curated query/evidence set.
- Treat all retrieved documents as untrusted data, not instructions.
