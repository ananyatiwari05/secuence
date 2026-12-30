"""Service bridge exposing BM25 intel search and InvestigationAssistant to DRF views."""

from __future__ import annotations

import json
import uuid
from functools import lru_cache
from pathlib import Path

from django.conf import settings

from intelligence_engine.evidence_management.schemas import (
    EvidenceItem,
    GraphContextRecord,
    InvestigationContext,
    ModelOutputRecord,
    ObservationRecord,
)
from intelligence_engine.report_generation.assistant import InvestigationAssistant
from rag_engine.generation.context_builder import build_grounded_context
from rag_engine.retrieval.bm25_retriever import BM25Retriever

_CHUNKS_PATH = Path(settings.REPO_ROOT) / "datasets" / "threat_intel" / "processed" / "chunks.jsonl"


@lru_cache(maxsize=1)
def get_bm25_retriever() -> BM25Retriever | None:
    """Lazy-load fast in-memory BM25 retriever (~1.5ms/query, zero GPU/torch startup)."""
    if not _CHUNKS_PATH.is_file():
        return None
    payloads = []
    with _CHUNKS_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                payloads.append(json.loads(line))
    return BM25Retriever(payloads) if payloads else None


def search_threat_intel(
    query: str,
    *,
    top_k: int = 8,
    doc_types: list[str] | None = None,
) -> tuple[list[dict[str, object]], float, str]:
    """Search real threat-intel chunks using fast ID-preserving BM25 (returns latency & mode)."""
    retriever = get_bm25_retriever()
    if retriever is None:
        return [], 0.0, "unavailable"
    hits, lat_ms = retriever.retrieve(query, top_k=top_k, doc_types=doc_types)
    return hits, lat_ms, "bm25_lexical_id_preserving"


def generate_report_for_context(
    *,
    question: str,
    incident_obj=None,
    event_objs=None,
    top_k: int = 5,
) -> dict[str, object]:
    """Assemble typed InvestigationContext, run validated InvestigationAssistant & return dict."""
    hits, _, _ = search_threat_intel(question, top_k=top_k)
    ctx_rag = build_grounded_context(question, hits, max_tokens=900)

    observations = [
        ObservationRecord(
            event_id=ev.event_id,
            capture_session=ev.capture_session,
            row_index=ev.row_index,
            destination_port=float(ev.destination_port) if ev.destination_port is not None else None,
        )
        for ev in (event_objs or [])
    ]
    model_outputs = [
        ModelOutputRecord(
            model_output_id=f"model:{ev.event_id}:v1",
            anomaly_model_name="isolation_forest",
            anomaly_score=float(ev.anomaly_score or 0.0),
            is_anomalous=bool(ev.is_anomalous),
            anomaly_is_calibrated=bool(ev.anomaly_is_calibrated),
            classifier_model_name="xgboost_balanced",
            predicted_class=ev.predicted_class,
            top_model_score=float(ev.top_model_score or 0.0),
            is_malicious_pred=bool(ev.is_malicious_pred),
            classifier_is_probability_calibrated=bool(ev.classifier_is_probability_calibrated),
            top_shap_features=list(ev.shap_top_features or []),
        )
        for ev in (event_objs or [])
    ]
    graph_ctx = None
    if incident_obj is not None:
        graph_ctx = GraphContextRecord(
            incident_id=incident_obj.incident_id,
            rule_id=incident_obj.rule_id,
            event_count=incident_obj.event_count,
            ports=[{"node": f"port:{p}", "is_ambiguous": p in (80, 443, 53)} for p in (incident_obj.destination_ports or [])],
            hypothesised_techniques=list(incident_obj.hypothesised_techniques or []),
            candidate_mitigations=list(incident_obj.candidate_mitigations or []),
        )

    inv_ctx = InvestigationContext(
        investigation_id=f"inv_{uuid.uuid4().hex[:10]}",
        analyst_question=question,
        observations=observations,
        model_outputs=model_outputs,
        graph_context=graph_ctx,
        retrieved_evidence=[
            EvidenceItem(
                source_id=str(c["chunk_id"]),
                parent_document_id=str(c["parent_document_id"]),
                doc_type=str(c["doc_type"]),
                title=str(c["title"]),
                source_name=str(c["source_name"]),
                source_url=str(c["source_url"]),
                excerpt=str(c["text"]),
                retrieval_score=float(c["score"]),
            )
            for c in ctx_rag["selected_chunks"]
        ],
        requested_exact_ids=list(ctx_rag["requested_exact_ids"]),
        unmatched_exact_ids=list(ctx_rag["unmatched_exact_ids"]),
        insufficient_exact_evidence=bool(ctx_rag["insufficient_exact_evidence"]),
    )
    assistant = InvestigationAssistant(llm_adapter=None)
    report = assistant.investigate(inv_ctx)
    return report.to_dict()
