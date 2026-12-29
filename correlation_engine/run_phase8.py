"""End-to-end Phase 8 runner: real threat-intel + scored CIC-IDS2017 test slice -> KG."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from correlation_engine.event_correlation.correlator import correlate_events
from correlation_engine.knowledge_graph.graph_builder import SecuenceKnowledgeGraph
from ml_engine.anomaly_detection.inference import AnomalyInferenceService
from ml_engine.classification.inference import ClassifierInferenceService
from rag_engine.ingestion.corpus_ingestor import ingest_full_rag_corpus


def _load_real_test_slice(csv_path: Path, *, max_rows: int = 2000, chunksize: int = 200_000) -> pd.DataFrame:
    """Sample a real, diverse slice strictly from CIC-IDS2017 `test` split rows."""
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False):
        te = chunk[chunk["split"] == "test"]
        if te.empty:
            continue
        # Keep benign + attack examples so we see correlation & alert reduction honestly.
        parts.append(te.sample(n=min(400, len(te)), random_state=42))
        if sum(len(p) for p in parts) >= max_rows * 2:
            break
    combined = pd.concat(parts, ignore_index=True)
    return combined.sample(n=min(max_rows, len(combined)), random_state=42).reset_index(drop=True)


def main() -> None:
    t0 = time.perf_counter()
    raw_intel_dir = Path("datasets/threat_intel/raw")
    featured_csv = Path("datasets/processed/cicids2017/cicids2017_featured.csv")

    intel_records = ingest_full_rag_corpus(
        raw_intel_dir,
        max_kev=500,
        max_techniques=None,
        max_mitigations=None,
    )

    sample_df = _load_real_test_slice(featured_csv, max_rows=2000)
    anom_svc = AnomalyInferenceService(Path("experiments/models/anomaly_phase2/isolation_forest"))
    clf_svc = ClassifierInferenceService(Path("experiments/models/classifier_phase3/xgboost_balanced"))

    anom_out = anom_svc.score_dataframe(sample_df)
    clf_out = clf_svc.predict_dataframe(sample_df)

    events: list[dict[str, object]] = []
    for idx in range(len(sample_df)):
        row = sample_df.iloc[idx]
        events.append(
            {
                "event_id": str(row["event_id"]),
                "capture_session": str(row["capture_session"]),
                "row_index": int(row["row_index"]),
                "destination_port": float(row["destination_port"]),
                "true_label_audit_only": str(row["label"]),
                "anomaly_score": float(anom_out.iloc[idx]["anomaly_score"]),
                "is_anomalous": bool(anom_out.iloc[idx]["is_anomalous"]),
                "predicted_class": str(clf_out.iloc[idx]["predicted_class"]),
                "is_malicious_pred": bool(clf_out.iloc[idx]["is_malicious_pred"]),
            }
        )

    incidents, corr_stats = correlate_events(events, max_row_gap=500, only_suspicious=True)

    kg = SecuenceKnowledgeGraph()
    for rec in intel_records:
        kg.ingest_threat_intel_record(rec)
    kg.link_curated_mitigations()

    events_by_id = {e["event_id"]: e for e in events}
    for inc in incidents:
        kg.ingest_event_and_incident(inc, events_by_id)

    sample_contexts = [
        kg.get_incident_context(inc.incident_id)
        for inc in sorted(incidents, key=lambda x: x.event_count, reverse=True)[:5]
    ]
    graph_stats = kg.summary_stats()
    kg_path = kg.export_json(Path("experiments/artifacts/secuence_kg.json"))

    results = {
        "experiment": "phase8_correlation_and_knowledge_graph",
        "real_cicids_test_rows_scored": len(events),
        "threat_intel_docs_ingested": len(intel_records),
        "ip_timestamp_note": (
            "CIC-IDS2017 MachineLearningCSV omits IP and timestamp columns; correlation uses "
            "real capture_session, row_index proximity (max_row_gap=500), and predicted_class. "
            "No synthetic IPs were fabricated."
        ),
        "correlation_stats": corr_stats,
        "graph_stats": graph_stats,
        "top_incident_samples": [inc.to_dict() for inc in sorted(incidents, key=lambda x: x.event_count, reverse=True)[:5]],
        "sample_graph_traversals": sample_contexts,
        "exported_graph_path": str(kg_path),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    out_json = Path("experiments/kg_phase8_results.json")
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "correlation_stats": corr_stats,
        "graph_stats": graph_stats,
        "sample_traversal_0": sample_contexts[0] if sample_contexts else None,
        "runtime_seconds": results["runtime_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
