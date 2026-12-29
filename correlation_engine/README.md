# `correlation_engine/` — Event Correlation & Knowledge Graph

- **Status:** Phase 8 complete (`3,231` nodes / `2,693` provenance-tagged edges; `76.84%` alert reduction on real scored CIC-IDS2017 test slice; `GRAPH_RAG.md` deferred).
- **Primary Stack:** NetworkX initially (Neo4j only if persistence/query needs justify it later)
- **Blueprint Mapping:** Component G (Event Correlation and Knowledge Graph)

## Submodules

- `event_correlation/` — Time-window, shared-entity, and behavioural correlation rules (deterministic baselines before clustering)
- `entity_resolution/` — Deduplicating and linking IP addresses, domains, vulnerabilities, techniques, events, and incidents
- `knowledge_graph/` — Typed graph schema, edge provenance/confidence, traversal queries, optional Graph RAG (only after standard RAG is evaluated)

## Guardrails

- Record evidence/provenance and confidence for every edge and correlation link.
- Explicitly test false-positive and ambiguous links.
