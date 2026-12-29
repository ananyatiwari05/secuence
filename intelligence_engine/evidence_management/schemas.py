"""Typed dataclasses defining SECUENCE's InvestigationContext and InvestigationReport."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class ObservationRecord:
    """Raw recorded telemetry facts — never mixed with model inferences."""

    event_id: str
    capture_session: str
    row_index: int
    destination_port: float | None
    flow_features_sample: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelOutputRecord:
    """Uncalibrated ML anomaly/classification outputs & non-causal SHAP attributions."""

    model_output_id: str
    anomaly_model_name: str
    anomaly_score: float
    is_anomalous: bool
    anomaly_is_calibrated: bool
    classifier_model_name: str
    predicted_class: str
    top_model_score: float
    is_malicious_pred: bool
    classifier_is_probability_calibrated: bool
    top_shap_features: list[dict[str, object]] = field(default_factory=list)
    shap_is_causal: bool = False


@dataclass(frozen=True)
class GraphContextRecord:
    """Correlated incident cluster & NetworkX traversal context."""

    incident_id: str | None
    rule_id: str | None
    event_count: int
    ports: list[dict[str, object]] = field(default_factory=list)
    hypothesised_techniques: list[str] = field(default_factory=list)
    candidate_mitigations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EvidenceItem:
    """Single provenance-tracked retrieved threat-intel chunk."""

    source_id: str  # chunk_id
    parent_document_id: str
    doc_type: str
    title: str
    source_name: str
    source_url: str
    excerpt: str
    retrieval_score: float | None = None


@dataclass
class InvestigationContext:
    """Complete typed bundle passed into the InvestigationAssistant."""

    investigation_id: str
    analyst_question: str
    observations: list[ObservationRecord]
    model_outputs: list[ModelOutputRecord]
    graph_context: GraphContextRecord | None
    retrieved_evidence: list[EvidenceItem]
    requested_exact_ids: list[str] = field(default_factory=list)
    unmatched_exact_ids: list[str] = field(default_factory=list)
    insufficient_exact_evidence: bool = False
    prompt_injection_flags: list[dict[str, str]] = field(default_factory=list)

    def valid_citation_ids(self) -> dict[str, str]:
        """Return map of every valid citation key -> human-readable origin description."""
        valid: dict[str, str] = {}
        for obs in self.observations:
            valid[f"event:{obs.event_id}"] = f"telemetry ({obs.capture_session})"
            valid[obs.event_id] = f"telemetry ({obs.capture_session})"
        for mo in self.model_outputs:
            valid[mo.model_output_id] = f"model ({mo.anomaly_model_name} + {mo.classifier_model_name})"
        if self.graph_context and self.graph_context.incident_id:
            valid[self.graph_context.incident_id] = f"graph incident ({self.graph_context.rule_id})"
            for tech in self.graph_context.hypothesised_techniques:
                valid[tech] = "graph hypothesis mapping"
            for mit in self.graph_context.candidate_mitigations:
                valid[mit] = "graph mitigation mapping"
        for ev in self.retrieved_evidence:
            valid[ev.source_id] = f"{ev.source_name}: {ev.title}"
            valid[ev.parent_document_id] = f"{ev.source_name}: {ev.title}"
        return valid

    def context_hash(self) -> str:
        """Deterministic SHA-256 hash binding a report to the exact evidence bundle."""
        serialised = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(serialised.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


REQUIRED_REPORT_KEYS: tuple[str, ...] = (
    "summary",
    "observations",
    "model_predictions",
    "retrieved_facts",
    "hypotheses",
    "potential_impact",
    "recommended_defensive_steps",
    "missing_evidence",
    "insufficient_evidence",
    "confirmed_attack",
    "cited_ids",
)


@dataclass
class InvestigationReport:
    """Validated, citation-checked defensive investigation report."""

    investigation_id: str
    context_hash: str
    generator_mode: str  # "llm_adapter:<provider>" | "deterministic_evidence_synthesizer"
    is_llm_generated: bool
    summary: str
    observations: list[str]
    model_predictions: list[str]
    retrieved_facts: list[dict[str, object]]
    hypotheses: list[str]
    potential_impact: str
    recommended_defensive_steps: list[str]
    missing_evidence: list[str]
    insufficient_evidence: bool
    confirmed_attack: bool  # Always False until human analyst verifies!
    cited_ids: list[str]
    resolved_citations: dict[str, str]
    rejected_citations: list[str]
    prompt_injection_warnings: list[dict[str, str]]
    validation_warnings: list[str]
    epistemic_notice: str = (
        "Automated triage assistance only. Anomaly scores and model confidences are "
        "uncalibrated; SHAP attribution is non-causal; analyst review is mandatory "
        "before confirming any incident or taking containment action."
    )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
