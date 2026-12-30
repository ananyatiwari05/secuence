# `tests/` — Verification & Evaluation Suite

- **Status:** Phase 12 verified — **`33/33`** Python engine tests (`tests/`), **`2/2`** Django DRF API tests (`backend/api/tests.py`), **`tsc --noEmit && vite build`** clean.
- **Primary Stack:** Pytest

## Planned Test Layers

- Unit & data-validation tests (schema checks, leakage guards, provenance)
- ML regression & artifact-loading tests (schema mismatch, invalid inputs)
- NLP extraction & normalisation evaluation checks
- RAG retrieval, exact-identifier (BM25), citation correctness, and insufficient-evidence tests
- Correlation false-positive and ambiguous-link tests
- Backend API, auth/permission, and integration tests
- End-to-end and security checks (input validation, prompt-injection handling, secrets hygiene)
