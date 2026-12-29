# `intelligence_engine/` — GenAI Security Investigation Assistant

- **Status:** Phase 9 complete (**Milestone C reached** — typed context, prompt-injection guard, citation validator, swappable `BaseLLMAdapter` + transparent `deterministic_evidence_synthesizer`, 3 real end-to-end reports verified).
- **Primary Stack:** Structured LLM outputs, typed context schemas, citation validators
- **Blueprint Mapping:** Component F (GenAI Security Investigation Assistant)

## Submodules

- `evidence_management/` — Typed context assembly combining raw telemetry, ML scores, SHAP attributions, graph links, and retrieved passages with source IDs
- `investigation/` — Query handling, grounding checks, prompt-injection defences, insufficient-evidence detection
- `report_generation/` — Structured report builder distinguishing observations, model outputs, retrieved facts, hypotheses, potential impact, and defensive next steps

## Guardrails

- Never invent a CVE, technique, indicator, source, asset relationship, root cause, or remediation claim.
- Never claim suspicious activity is a confirmed attack without adequate evidence; analyst review remains central.
