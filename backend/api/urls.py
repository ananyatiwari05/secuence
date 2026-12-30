"""API URL routes."""

from django.urls import path

from api.views import (
    AnalystFeedbackListCreateView,
    AuditRecordListView,
    GenerateInvestigationReportView,
    HealthView,
    IncidentDetailView,
    IncidentListView,
    InvestigationReportListView,
    ModelRunListView,
    OverviewView,
    SecurityEventDetailView,
    SecurityEventListView,
    ThreatIntelSearchView,
)

urlpatterns = [
    path("health/", HealthView.as_view(), name="api-health"),
    path("overview/", OverviewView.as_view(), name="api-overview"),
    path("events/", SecurityEventListView.as_view(), name="api-events"),
    path("events/<str:event_id>/", SecurityEventDetailView.as_view(), name="api-event-detail"),
    path("incidents/", IncidentListView.as_view(), name="api-incidents"),
    path("incidents/<str:incident_id>/", IncidentDetailView.as_view(), name="api-incident-detail"),
    path("intel/", ThreatIntelSearchView.as_view(), name="api-intel"),
    path("reports/", InvestigationReportListView.as_view(), name="api-reports"),
    path("reports/generate/", GenerateInvestigationReportView.as_view(), name="api-report-generate"),
    path("feedback/", AnalystFeedbackListCreateView.as_view(), name="api-feedback"),
    path("model-runs/", ModelRunListView.as_view(), name="api-model-runs"),
    path("audit/", AuditRecordListView.as_view(), name="api-audit"),
]
