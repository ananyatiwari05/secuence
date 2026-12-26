# `tests/` — Verification & Evaluation Suite

- **Status:** Not started (Planned incrementally from **Phase 1**, consolidated in **Phase 12**)
- **Primary Stack:** Pytest

## Planned Test Layers

- Unit & data-validation tests (schema checks, leakage guards, provenance)
- ML regression & artifact-loading tests (schema mismatch, invalid inputs)
- NLP extraction & normalisation evaluation checks
- RAG retrieval, exact-identifier (BM25), citation correctness, and insufficient-evidence tests
- Correlation false-positive and ambiguous-link tests
- Backend API, auth/permission, and integration tests
- End-to-end and security checks (input validation, prompt-injection handling, secrets hygiene)
