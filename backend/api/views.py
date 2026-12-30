"""DRF API views exposing SECUENCE telemetry, incidents, intel search, reports & audit."""

from __future__ import annotations

from django.db import connection
from django.db.models import Count
from django.shortcuts import get_object_or_404
from rest_framework import generics, permissions, status
from rest_framework.response import Response
from rest_framework.views import APIView

from api.serializers import (
    AnalystFeedbackSerializer,
    AuditRecordSerializer,
    GenerateReportRequestSerializer,
    IncidentSerializer,
    InvestigationReportSerializer,
    ModelRunSerializer,
    SecurityEventSerializer,
    ThreatIntelSourceSerializer,
)
from authentication.views import record_audit
from database.models import (
    AnalystFeedback,
    AuditRecord,
    Incident,
    InvestigationReportRecord,
    ModelRun,
    SecurityEvent,
    ThreatIntelSource,
)
from services.engine_bridge import generate_report_for_context, search_threat_intel


class HealthView(APIView):
    """Public liveness check verifying Django & DB connectivity."""

    permission_classes = [permissions.AllowAny]

    def get(self, request):
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            db_ok = cursor.fetchone()[0] == 1
        return Response({"status": "ok" if db_ok else "degraded", "database_connected": db_ok})


class OverviewView(APIView):
    """Real database-backed overview metrics (zero fabricated values)."""

    def get(self, request):
        class_counts = dict(
            SecurityEvent.objects.values_list("predicted_class").annotate(c=Count("id")).values_list("predicted_class", "c")
        )
        incident_status_counts = dict(
            Incident.objects.values_list("status").annotate(c=Count("id")).values_list("status", "c")
        )
        return Response(
            {
                "events_total": SecurityEvent.objects.count(),
                "anomalous_events": SecurityEvent.objects.filter(is_anomalous=True).count(),
                "malicious_predicted_events": SecurityEvent.objects.filter(is_malicious_pred=True).count(),
                "incidents_total": Incident.objects.count(),
                "intel_documents_total": ThreatIntelSource.objects.count(),
                "reports_total": InvestigationReportRecord.objects.count(),
                "feedback_total": AnalystFeedback.objects.count(),
                "model_runs_total": ModelRun.objects.count(),
                "predicted_class_counts": class_counts,
                "incident_status_counts": incident_status_counts,
                "metrics_source": "live_database_aggregates",
            }
        )


class SecurityEventListView(generics.ListAPIView):
    serializer_class = SecurityEventSerializer

    def get_queryset(self):
        qs = SecurityEvent.objects.select_related("incident").all()
        pred_cls = self.request.query_params.get("predicted_class")
        session = self.request.query_params.get("capture_session")
        anom = self.request.query_params.get("is_anomalous")
        if pred_cls:
            qs = qs.filter(predicted_class=pred_cls)
        if session:
            qs = qs.filter(capture_session=session)
        if anom in ("true", "1"):
            qs = qs.filter(is_anomalous=True)
        elif anom in ("false", "0"):
            qs = qs.filter(is_anomalous=False)
        return qs


class SecurityEventDetailView(APIView):
    def get(self, request, event_id: str):
        ev = get_object_or_404(SecurityEvent.objects.select_related("incident"), event_id=event_id)
        return Response(SecurityEventSerializer(ev).data)


class IncidentListView(generics.ListAPIView):
    serializer_class = IncidentSerializer

    def get_queryset(self):
        qs = Incident.objects.all()
        st = self.request.query_params.get("status")
        if st:
            qs = qs.filter(status=st)
        return qs


class IncidentDetailView(APIView):
    def get(self, request, incident_id: str):
        inc = get_object_or_404(Incident, incident_id=incident_id)
        data = IncidentSerializer(inc).data
        data["sample_events"] = SecurityEventSerializer(inc.events.all()[:10], many=True).data
        data["feedback"] = AnalystFeedbackSerializer(inc.feedback.all()[:10], many=True).data
        data["reports"] = InvestigationReportSerializer(inc.reports.all()[:5], many=True).data
        return Response(data)


class ThreatIntelSearchView(APIView):
    """Live ID-preserving BM25 search over indexed threat-intel chunks (falls back to DB list)."""

    def get(self, request):
        query = str(request.query_params.get("q", "")).strip()
        doc_type = str(request.query_params.get("doc_type", "")).strip()
        doc_types = [doc_type] if doc_type else None

        if not query:
            qs = ThreatIntelSource.objects.all()
            if doc_type:
                qs = qs.filter(doc_type=doc_type)
            items = ThreatIntelSourceSerializer(qs[:20], many=True).data
            return Response({"query": "", "mode": "database_browse", "latency_ms": 0.0, "results": items})

        hits, lat_ms, mode = search_threat_intel(query, top_k=10, doc_types=doc_types)
        record_audit(request.user, "intel.search", f"q:{query[:64]}", {"hits": len(hits), "mode": mode})
        return Response({"query": query, "mode": mode, "latency_ms": lat_ms, "results": hits})


class InvestigationReportListView(generics.ListAPIView):
    serializer_class = InvestigationReportSerializer
    queryset = InvestigationReportRecord.objects.select_related("incident", "created_by").all()


class GenerateInvestigationReportView(APIView):
    """Validate input, run InvestigationAssistant, persist cited report & write audit entry."""

    def post(self, request):
        ser = GenerateReportRequestSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        question = ser.validated_data["question"]
        incident_id = ser.validated_data.get("incident_id", "").strip()
        top_k = ser.validated_data["top_k"]

        inc_obj = None
        event_objs = []
        if incident_id:
            inc_obj = get_object_or_404(Incident, incident_id=incident_id)
            event_objs = list(inc_obj.events.all()[:3])

        report_dict = generate_report_for_context(
            question=question,
            incident_obj=inc_obj,
            event_objs=event_objs,
            top_k=top_k,
        )
        rec = InvestigationReportRecord.objects.create(
            investigation_id=report_dict["investigation_id"],
            incident=inc_obj,
            context_hash=report_dict["context_hash"],
            generator_mode=report_dict["generator_mode"],
            is_llm_generated=report_dict["is_llm_generated"],
            summary=report_dict["summary"],
            insufficient_evidence=report_dict["insufficient_evidence"],
            confirmed_attack=report_dict["confirmed_attack"],
            report_payload=report_dict,
            created_by=request.user,
        )
        record_audit(
            request.user,
            "report.generated",
            rec.investigation_id,
            {
                "incident_id": incident_id or None,
                "insufficient_evidence": rec.insufficient_evidence,
                "resolved_citations": len(report_dict.get("resolved_citations", {})),
            },
        )
        return Response(InvestigationReportSerializer(rec).data, status=status.HTTP_201_CREATED)


class AnalystFeedbackListCreateView(APIView):
    def get(self, request):
        qs = AnalystFeedback.objects.select_related("incident", "analyst").all()[:50]
        return Response(AnalystFeedbackSerializer(qs, many=True).data)

    def post(self, request):
        ser = AnalystFeedbackSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        inc = Incident.objects.get(incident_id=ser.validated_data["incident_id"])
        decision = ser.validated_data["decision"]
        notes = ser.validated_data.get("notes", "")
        fb = AnalystFeedback.objects.create(
            incident=inc,
            analyst=request.user,
            decision=decision,
            notes=notes,
        )
        if decision in ("confirmed_malicious", "false_positive", "resolved"):
            inc.status = decision
            inc.save(update_fields=["status"])
        record_audit(request.user, "feedback.recorded", inc.incident_id, {"decision": decision})
        return Response(AnalystFeedbackSerializer(fb).data, status=status.HTTP_201_CREATED)


class ModelRunListView(generics.ListAPIView):
    serializer_class = ModelRunSerializer
    queryset = ModelRun.objects.all()


class AuditRecordListView(generics.ListAPIView):
    """Admin-only append-only audit trail endpoint (demonstrates RBAC boundary)."""

    permission_classes = [permissions.IsAdminUser]
    serializer_class = AuditRecordSerializer
    queryset = AuditRecord.objects.all()
