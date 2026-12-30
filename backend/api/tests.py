"""Integration, auth, permission, validation & audit tests for Phase 10 Django API."""

from __future__ import annotations

from django.contrib.auth import get_user_model
from django.test import TestCase
from rest_framework.test import APIClient

from database.models import AuditRecord, Incident, SecurityEvent


class SecuenceAPITests(TestCase):
    def setUp(self) -> None:
        User = get_user_model()
        self.analyst = User.objects.create_user(username="analyst1", password="strong-test-password-1")
        self.admin = User.objects.create_superuser(username="admin1", password="strong-admin-password-1", email="a@example.com")

        self.inc = Incident.objects.create(
            incident_id="inc_test_001",
            rule_id="R1_SESSION_CLASS_BURST",
            rationale="Grouped test burst",
            capture_session="friday_afternoon_ddos",
            predicted_classes=["DDoS"],
            event_count=2,
            destination_ports=[80],
            max_anomaly_score=0.45,
            hypothesised_techniques=["technique:T1498.001"],
            candidate_mitigations=["mitigation:M1037"],
        )
        self.ev = SecurityEvent.objects.create(
            event_id="friday_afternoon_ddos:000001",
            capture_session="friday_afternoon_ddos",
            row_index=1,
            destination_port=80,
            anomaly_score=0.45,
            is_anomalous=False,
            predicted_class="DDoS",
            top_model_score=0.99,
            is_malicious_pred=True,
            shap_top_features=[{"feature": "min_seg_size_forward", "shap_value": 2.1}],
            incident=self.inc,
        )
        self.client = APIClient()

    def test_health_public_and_protected_endpoints_require_auth(self) -> None:
        h = self.client.get("/api/health/")
        self.assertEqual(h.status_code, 200)
        self.assertTrue(h.data["database_connected"])

        unauth = self.client.get("/api/overview/")
        self.assertEqual(unauth.status_code, 401)

    def test_token_auth_rbac_and_audit_trail(self) -> None:
        bad = self.client.post("/api/auth/token/", {"username": "analyst1", "password": "wrong"}, format="json")
        self.assertEqual(bad.status_code, 401)

        login = self.client.post("/api/auth/token/", {"username": "analyst1", "password": "strong-test-password-1"}, format="json")
        self.assertEqual(login.status_code, 200)
        token = login.data["token"]
        self.client.credentials(HTTP_AUTHORIZATION=f"Token {token}")

        # Analyst can view overview, events, incidents, intel search.
        ov = self.client.get("/api/overview/")
        self.assertEqual(ov.status_code, 200)
        self.assertEqual(ov.data["events_total"], 1)
        self.assertEqual(ov.data["incidents_total"], 1)

        # Non-admin analyst MUST be forbidden from /api/audit/.
        audit_denied = self.client.get("/api/audit/")
        self.assertEqual(audit_denied.status_code, 403)

        # Analyst can generate a grounded report (triggers live citation check & audit entry!).
        rep = self.client.post(
            "/api/reports/generate/",
            {"question": "CVE-2099-9999999 nonexistent test", "incident_id": "inc_test_001", "top_k": 3},
            format="json",
        )
        self.assertEqual(rep.status_code, 201)
        self.assertFalse(rep.data["confirmed_attack"])
        self.assertTrue(rep.data["insufficient_evidence"])

        # Analyst feedback updates incident status & appends AuditRecord.
        fb = self.client.post(
            "/api/feedback/",
            {"incident_id": "inc_test_001", "decision": "false_positive", "notes": "Verified load test."},
            format="json",
        )
        self.assertEqual(fb.status_code, 201)
        self.inc.refresh_from_db()
        self.assertEqual(self.inc.status, "false_positive")

        # Validation rejects invalid feedback incident_id.
        bad_fb = self.client.post("/api/feedback/", {"incident_id": "inc_missing", "decision": "resolved"}, format="json")
        self.assertEqual(bad_fb.status_code, 400)

        # Admin can read append-only audit trail.
        self.client.force_authenticate(user=self.admin)
        audit_ok = self.client.get("/api/audit/")
        self.assertEqual(audit_ok.status_code, 200)
        self.assertGreaterEqual(AuditRecord.objects.count(), 3)
