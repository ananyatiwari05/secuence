"""PostgreSQL/SQLite ORM models for events, assets, incidents, runs, intel, reports, feedback & audit."""

from __future__ import annotations

from django.conf import settings
from django.db import models


class ModelRun(models.Model):
    """Versioned offline ML/RAG benchmark run metadata (never stores raw model binaries)."""

    run_id = models.CharField(max_length=96, unique=True)
    phase = models.CharField(max_length=32)
    model_name = models.CharField(max_length=96)
    model_version = models.CharField(max_length=96)
    dataset_name = models.CharField(max_length=64)
    metrics_json = models.JSONField(default=dict)
    is_calibrated = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class Asset(models.Model):
    """Network asset record (ready for future IP/hostname-bearing telemetry)."""

    asset_id = models.CharField(max_length=96, unique=True)
    hostname = models.CharField(max_length=255, blank=True, default="")
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    asset_type = models.CharField(max_length=64, default="unknown")
    criticality = models.CharField(max_length=32, default="medium")
    notes = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)


class Incident(models.Model):
    """Correlated candidate incident cluster requiring human analyst verification."""

    STATUS_CHOICES = [
        ("candidate_unverified", "Candidate (Unverified)"),
        ("confirmed_malicious", "Confirmed Malicious"),
        ("false_positive", "False Positive"),
        ("resolved", "Resolved"),
    ]

    incident_id = models.CharField(max_length=64, unique=True)
    rule_id = models.CharField(max_length=64)
    rationale = models.TextField()
    status = models.CharField(max_length=32, choices=STATUS_CHOICES, default="candidate_unverified")
    capture_session = models.CharField(max_length=96, blank=True, default="")
    predicted_classes = models.JSONField(default=list)
    event_count = models.PositiveIntegerField(default=0)
    destination_ports = models.JSONField(default=list)
    max_anomaly_score = models.FloatField(null=True, blank=True)
    hypothesised_techniques = models.JSONField(default=list)
    candidate_mitigations = models.JSONField(default=list)
    confidence_note = models.CharField(max_length=160, default="deterministic_correlation_requires_analyst_review")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-event_count", "incident_id"]


class SecurityEvent(models.Model):
    """Observed network-flow record paired with uncalibrated ML scores & SHAP attributions."""

    event_id = models.CharField(max_length=96, unique=True)
    capture_session = models.CharField(max_length=96, db_index=True)
    row_index = models.IntegerField()
    destination_port = models.IntegerField(null=True, blank=True)
    anomaly_score = models.FloatField(null=True, blank=True)
    is_anomalous = models.BooleanField(default=False, db_index=True)
    anomaly_is_calibrated = models.BooleanField(default=False)
    predicted_class = models.CharField(max_length=64, db_index=True, default="UNKNOWN")
    top_model_score = models.FloatField(null=True, blank=True)
    is_malicious_pred = models.BooleanField(default=False, db_index=True)
    classifier_is_probability_calibrated = models.BooleanField(default=False)
    shap_top_features = models.JSONField(default=list)
    shap_is_causal = models.BooleanField(default=False)
    incident = models.ForeignKey(
        Incident,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="events",
    )
    asset = models.ForeignKey(
        Asset,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="events",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["capture_session", "row_index"]


class ThreatIntelSource(models.Model):
    """Provenance-tracked threat intelligence document (CISA KEV, MITRE ATT&CK, NVD)."""

    document_id = models.CharField(max_length=128, unique=True)
    doc_type = models.CharField(max_length=64, db_index=True)
    title = models.CharField(max_length=512)
    excerpt = models.TextField()
    source_name = models.CharField(max_length=128, db_index=True)
    source_url = models.URLField(max_length=512)
    publisher = models.CharField(max_length=255)
    source_version = models.CharField(max_length=64, default="unknown")
    licence = models.CharField(max_length=255, blank=True, default="")
    primary_ids = models.JSONField(default=list)
    retrieved_at = models.CharField(max_length=64, blank=True, default="")

    class Meta:
        ordering = ["doc_type", "document_id"]


class InvestigationReportRecord(models.Model):
    """Persisted, validated InvestigationReport with full citation auditability."""

    investigation_id = models.CharField(max_length=96, unique=True)
    incident = models.ForeignKey(
        Incident,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="reports",
    )
    context_hash = models.CharField(max_length=32)
    generator_mode = models.CharField(max_length=96)
    is_llm_generated = models.BooleanField(default=False)
    summary = models.TextField()
    insufficient_evidence = models.BooleanField(default=False)
    confirmed_attack = models.BooleanField(default=False)
    report_payload = models.JSONField(default=dict)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class AnalystFeedback(models.Model):
    """Auditable human analyst confirmation, false-positive marking, notes & resolution."""

    DECISION_CHOICES = [
        ("confirmed_malicious", "Confirmed Malicious"),
        ("false_positive", "False Positive"),
        ("needs_more_data", "Needs More Data"),
        ("resolved", "Resolved"),
    ]

    incident = models.ForeignKey(
        Incident,
        on_delete=models.CASCADE,
        related_name="feedback",
    )
    analyst = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
    )
    decision = models.CharField(max_length=32, choices=DECISION_CHOICES)
    notes = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class AuditRecord(models.Model):
    """Append-only security audit trail (never stores passwords, tokens, or raw payloads)."""

    request_id = models.CharField(max_length=64)
    actor = models.CharField(max_length=150)
    action = models.CharField(max_length=96, db_index=True)
    resource = models.CharField(max_length=160)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
