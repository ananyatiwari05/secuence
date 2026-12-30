"""Authentication endpoints & append-only audit helper."""

from __future__ import annotations

import uuid

from django.contrib.auth import authenticate
from rest_framework import permissions, status
from rest_framework.authtoken.models import Token
from rest_framework.response import Response
from rest_framework.views import APIView

from database.models import AuditRecord


def record_audit(user, action: str, resource: str, metadata: dict[str, object] | None = None) -> AuditRecord:
    """Write an append-only audit entry without logging credentials or raw secrets."""
    actor = getattr(user, "username", "anonymous") if user and user.is_authenticated else "anonymous"
    return AuditRecord.objects.create(
        request_id=uuid.uuid4().hex[:16],
        actor=actor,
        action=action,
        resource=resource,
        metadata=metadata or {},
    )


class TokenLoginView(APIView):
    """Exchange username/password for DRF auth token (never logs password)."""

    permission_classes = [permissions.AllowAny]

    def post(self, request):
        username = str(request.data.get("username", "")).strip()
        password = str(request.data.get("password", ""))
        if not username or not password:
            return Response({"detail": "username and password are required."}, status=status.HTTP_400_BAD_REQUEST)
        user = authenticate(request, username=username, password=password)
        if user is None:
            record_audit(None, "auth.login_failed", f"user:{username}")
            return Response({"detail": "Invalid credentials."}, status=status.HTTP_401_UNAUTHORIZED)
        token, _ = Token.objects.get_or_create(user=user)
        record_audit(user, "auth.login_success", f"user:{user.username}")
        return Response({"token": token.key, "username": user.username, "is_staff": user.is_staff})


class MeView(APIView):
    """Return authenticated user identity."""

    def get(self, request):
        return Response(
            {
                "username": request.user.username,
                "is_staff": request.user.is_staff,
            }
        )
