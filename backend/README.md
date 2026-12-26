# `backend/` — Application Backend & Service Integration

- **Status:** Not started (Planned for **Phase 10**)
- **Primary Stack:** Django + Django REST Framework, PostgreSQL, Celery + Redis (only where async work is justified)
- **Blueprint Mapping:** Layer integration & end-to-end API surface

## Submodules

- `api/` — REST API endpoints, validation, pagination, error contracts
- `authentication/` — Authentication, authorisation, access boundaries, audit trail
- `database/` — PostgreSQL ORM models and migrations (events, assets, incidents, model runs, source documents, retrieved evidence, analyst feedback, audit records)
- `services/` — Service adapters connecting ML, NLP, RAG, Correlation, and Investigation engines

## Guardrails

- Keep Django as the primary backend (do not introduce a separate FastAPI inference service unless workload isolation justifies it).
- Keep model training separate from online inference.
- Validate all external inputs and avoid returning sensitive raw data unnecessarily.
- Note: The blueprint references an "existing Django + DRF backend", so confirm during Phase 0 whether an external backend exists or this directory starts greenfield.
