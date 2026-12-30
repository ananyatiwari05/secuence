# `backend/` — Application Backend & Service Integration

- **Status:** Phase 10 complete (greenfield Django `6.1.4` + DRF `3.18.3` API migrated, seeded with real Phases 2–9 outputs, auth/RBAC/audit & integration tests passing).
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
- Build as a **greenfield Django + DRF** project (confirmed in Phase 0; see [ADR-001](../docs/DECISIONS/ADR-001-initial-architecture.md)).
