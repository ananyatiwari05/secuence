"""DRF serializers enforcing strict input validation and honest field naming."""

from __future__ import annotations

from rest_framework import serializers

from database.models import (
    AnalystFeedback,
    AuditRecord,
    Incident,
    InvestigationReportRecord,
    ModelRun,
    SecurityEvent,
    ThreatIntelSource,
)


class ModelRunSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelRun
        fields = [
            "run_id",
            "phase",
            "model_name",
            "model_version",
            "dataset_name",
            "metrics_json",
            "is_calibrated",
            "created_at",
        ]


class SecurityEventSerializer(serializers.ModelSerializer):
    incident_id = serializers.CharField(source="incident.incident_id", read_only=True, default=None)

    class Meta:
        model = SecurityEvent
        fields = [
            "event_id",
            "capture_session",
            "row_index",
            "destination_port",
            "anomaly_score",
            "is_anomalous",
            "anomaly_is_calibrated",
            "predicted_class",
            "top_model_score",
            "is_malicious_pred",
            "classifier_is_probability_calibrated",
            "shap_top_features",
            "shap_is_causal",
            "incident_id",
            "created_at",
        ]


class IncidentSerializer(serializers.ModelSerializer):
    feedback_count = serializers.SerializerMethodField()

    class Meta:
        model = Incident
        fields = [
            "incident_id",
            "rule_id",
            "rationale",
            "status",
            "capture_session",
            "predicted_classes",
            "event_count",
            "destination_ports",
            "max_anomaly_score",
            "hypothesised_techniques",
            "candidate_mitigations",
            "confidence_note",
            "feedback_count",
            "created_at",
        ]

    def get_feedback_count(self, obj: Incident) -> int:
        return obj.feedback.count()


class ThreatIntelSourceSerializer(serializers.ModelSerializer):
    class Meta:
        model = ThreatIntelSource
        fields = [
            "document_id",
            "doc_type",
            "title",
            "excerpt",
            "source_name",
            "source_url",
            "publisher",
            "source_version",
            "licence",
            "primary_ids",
            "retrieved_at",
        ]


class InvestigationReportSerializer(serializers.ModelSerializer):
    incident_id = serializers.CharField(source="incident.incident_id", read_only=True, default=None)
    created_by = serializers.CharField(source="created_by.username", read_only=True, default=None)

    class Meta:
        model = InvestigationReportRecord
        fields = [
            "investigation_id",
            "incident_id",
            "context_hash",
            "generator_mode",
            "is_llm_generated",
            "summary",
            "insufficient_evidence",
            "confirmed_attack",
            "report_payload",
            "created_by",
            "created_at",
        ]


class GenerateReportRequestSerializer(serializers.Serializer):
    question = serializers.CharField(min_length=3, max_length=600)
    incident_id = serializers.CharField(required=False, allow_blank=True, max_length=64)
    top_k = serializers.IntegerField(required=False, default=5, min_value=1, max_value=12)


class AnalystFeedbackSerializer(serializers.ModelSerializer):
    incident_id = serializers.CharField(write_only=True, max_length=64)
    incident_ref = serializers.CharField(source="incident.incident_id", read_only=True)
    analyst = serializers.CharField(source="analyst.username", read_only=True, default=None)

    class Meta:
        model = AnalystFeedback
        fields = ["id", "incident_id", "incident_ref", "analyst", "decision", "notes", "created_at"]
        read_only_fields = ["id", "incident_ref", "analyst", "created_at"]

    def validate_incident_id(self, value: str) -> str:
        if not Incident.objects.filter(incident_id=value).exists():
            raise serializers.ValidationError(f"Incident '{value}' does not exist.")
        return value


class AuditRecordSerializer(serializers.ModelSerializer):
    class Meta:
        model = AuditRecord
        fields = ["request_id", "actor", "action", "resource", "metadata", "created_at"]
