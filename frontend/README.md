# `frontend/` — Analyst Dashboard & Investigation Interface

- **Status:** Phase 11 complete (**Milestone D reached** — React `19` + TypeScript + Vite + Tailwind CSS `4.1` console passing `tsc --noEmit && vite build` in `528ms` with `0` npm vulnerabilities).
- **Run locally:** `npm --prefix frontend run dev` (proxies `/api` → `http://127.0.0.1:8000`; run `python3 backend/manage.py runserver 8000` alongside it).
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
