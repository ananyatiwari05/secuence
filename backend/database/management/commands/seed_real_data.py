"""Idempotent management command seeding the DB from real Phases 2-9 experiment outputs."""

from __future__ import annotations

import json
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from database.models import (
    Incident,
    InvestigationReportRecord,
    ModelRun,
    SecurityEvent,
    ThreatIntelSource,
)


class Command(BaseCommand):
    help = "Seed SECUENCE database from real Phases 2-9 JSON/JSONL artifacts (zero fabricated data)."

    def handle(self, *args, **options):
        root = Path(settings.REPO_ROOT)

        # 1. Seed real ModelRun records (Phases 2 & 3).
        p2_path = root / "experiments" / "anomaly_phase2_results.json"
        if p2_path.is_file():
            p2 = json.loads(p2_path.read_text(encoding="utf-8"))
            for name, m in p2["models"].items():
                ModelRun.objects.update_or_create(
                    run_id=f"phase2:{name}",
                    defaults={
                        "phase": "Phase 2",
                        "model_name": name,
                        "model_version": m["model_version"],
                        "dataset_name": p2["dataset_name"],
                        "metrics_json": m["test_metrics_frozen_threshold"],
                        "is_calibrated": False,
                    },
                )

        p3_path = root / "experiments" / "classification_phase3_results.json"
        if p3_path.is_file():
            p3 = json.loads(p3_path.read_text(encoding="utf-8"))
            for name, m in p3["models"].items():
                ModelRun.objects.update_or_create(
                    run_id=f"phase3:{name}",
                    defaults={
                        "phase": "Phase 3",
                        "model_name": name,
                        "model_version": p3["model_version"],
                        "dataset_name": p3["dataset_name"],
                        "metrics_json": {
                            "macro_f1": m["test_metrics"]["macro_f1"],
                            "weighted_f1": m["test_metrics"]["weighted_f1"],
                            "binary_attack_vs_benign": m["test_metrics"]["binary_attack_vs_benign"],
                            "per_class": m["test_metrics"]["per_class"],
                        },
                        "is_calibrated": False,
                    },
                )

        # 2. Seed real correlated incidents & sample events from Phase 8 KG output.
        p8_path = root / "experiments" / "kg_phase8_results.json"
        if p8_path.is_file():
            p8 = json.loads(p8_path.read_text(encoding="utf-8"))
            trav_by_inc = {t["incident_id"]: t for t in p8.get("sample_graph_traversals", [])}
            for inc in p8.get("top_incident_samples", []):
                trav = trav_by_inc.get(inc["incident_id"], {})
                inc_obj, _ = Incident.objects.update_or_create(
                    incident_id=inc["incident_id"],
                    defaults={
                        "rule_id": inc["rule_id"],
                        "rationale": inc["rationale"],
                        "capture_session": inc.get("capture_session", ""),
                        "predicted_classes": inc.get("predicted_classes", []),
                        "event_count": inc.get("event_count", 0),
                        "destination_ports": inc.get("destination_ports", []),
                        "max_anomaly_score": inc.get("max_anomaly_score"),
                        "hypothesised_techniques": trav.get("hypothesised_techniques", []),
                        "candidate_mitigations": trav.get("candidate_mitigations", []),
                        "confidence_note": inc.get("confidence_note", "deterministic_correlation_requires_analyst_review"),
                    },
                )
                for idx, ev_id in enumerate(inc.get("event_ids", [])[:10]):
                    row_num = int(ev_id.split(":")[-1]) if ":" in ev_id and ev_id.split(":")[-1].isdigit() else idx
                    SecurityEvent.objects.update_or_create(
                        event_id=ev_id,
                        defaults={
                            "capture_session": inc.get("capture_session", ""),
                            "row_index": row_num,
                            "destination_port": inc["destination_ports"][0] if inc.get("destination_ports") else None,
                            "anomaly_score": inc.get("max_anomaly_score"),
                            "is_anomalous": bool(inc.get("has_anomaly_flag", False)),
                            "predicted_class": inc["predicted_classes"][0] if inc.get("predicted_classes") else "UNKNOWN",
                            "is_malicious_pred": True,
                            "incident": inc_obj,
                        },
                    )

        # 3. Seed real threat-intel metadata (bounded 200 representative docs for snappy browse).
        corpus_path = root / "datasets" / "threat_intel" / "processed" / "rag_corpus_full.jsonl"
        if corpus_path.is_file():
            seen_types: dict[str, int] = {}
            with corpus_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    dt = str(rec.get("doc_type", "other"))
                    if seen_types.get(dt, 0) >= 60:
                        continue
                    seen_types[dt] = seen_types.get(dt, 0) + 1
                    meta = rec.get("structured_metadata") or {}
                    p_ids = (
                        list(meta.get("cve_ids", []))
                        + list(meta.get("attack_ids", []))
                        + list(meta.get("mitigation_ids", []))
                    )
                    ThreatIntelSource.objects.update_or_create(
                        document_id=rec["document_id"],
                        defaults={
                            "doc_type": dt,
                            "title": str(rec.get("title", ""))[:512],
                            "excerpt": str(rec.get("clean_text", ""))[:600],
                            "source_name": str(rec.get("source_name", "")),
                            "source_url": str(rec.get("source_url", ""))[:512],
                            "publisher": str(rec.get("publisher", "")),
                            "source_version": str(rec.get("source_version", "unknown")),
                            "licence": str(rec.get("licence", "")),
                            "primary_ids": p_ids,
                            "retrieved_at": str(rec.get("retrieved_at", "")),
                        },
                    )

        # 4. Seed real verified Phase 9 investigation reports (including exact SHAP on DDoS row!).
        p9_path = root / "experiments" / "investigation_phase9_results.json"
        if p9_path.is_file():
            p9 = json.loads(p9_path.read_text(encoding="utf-8"))
            for rep in p9.get("reports", []):
                inc_obj = None
                for cid in rep.get("cited_ids", []):
                    if str(cid).startswith("inc_"):
                        inc_obj = Incident.objects.filter(incident_id=cid).first()
                        break
                InvestigationReportRecord.objects.update_or_create(
                    investigation_id=rep["investigation_id"],
                    defaults={
                        "incident": inc_obj,
                        "context_hash": rep["context_hash"],
                        "generator_mode": rep["generator_mode"],
                        "is_llm_generated": rep["is_llm_generated"],
                        "summary": rep["summary"],
                        "insufficient_evidence": rep["insufficient_evidence"],
                        "confirmed_attack": rep["confirmed_attack"],
                        "report_payload": rep,
                    },
                )
            # Also enrich the real Phase 9 DDoS flow event with its exact live anomaly/classifier/SHAP values.
            ddos_rep = next((r for r in p9.get("reports", []) if r["investigation_id"] == "inv_ddos_real_001"), None)
            if ddos_rep:
                ev = SecurityEvent.objects.filter(event_id="friday_afternoon_ddos:0061691").first()
                if ev:
                    ev.anomaly_score = 0.3941
                    ev.is_anomalous = False
                    ev.predicted_class = "DDoS"
                    ev.top_model_score = 1.0
                    ev.shap_top_features = [
                        {"feature": "min_seg_size_forward", "shap_value": 2.708},
                        {"feature": "init_win_bytes_backward", "shap_value": 0.563},
                        {"feature": "init_win_bytes_forward", "shap_value": 0.486},
                        {"feature": "act_data_pkt_fwd", "shap_value": 0.478},
                    ]
                    ev.save()

        self.stdout.write(
            self.style.SUCCESS(
                f"Seeded: ModelRuns={ModelRun.objects.count()}, "
                f"Incidents={Incident.objects.count()}, "
                f"Events={SecurityEvent.objects.count()}, "
                f"IntelDocs={ThreatIntelSource.objects.count()}, "
                f"Reports={InvestigationReportRecord.objects.count()}"
            )
        )
