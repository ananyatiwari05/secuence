# `frontend/` — Analyst Dashboard & Investigation Interface

- **Status:** Not started (Planned for **Phase 11**)
- **Primary Stack:** React + TypeScript, Tailwind CSS, Plotly / Chart.js
- **Blueprint Mapping:** Analyst UI & end-to-end investigation workflows

## Planned Views

- Overview dashboard (backed by real API data — no fabricated metrics)
- Event list and detail inspection
- Anomaly scores and supervised classification / SHAP explanations
- Threat-intelligence hybrid search
- Incident timeline & entity/evidence explorer
- Investigation report viewer with citations and uncertainty indicators

## Guardrails

- Implement explicit loading, empty, error, and insufficient-evidence states.
- Surface source evidence and model uncertainty clearly instead of hiding them behind a single severity score.
