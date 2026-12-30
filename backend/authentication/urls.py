"""Auth URL routes."""

from django.urls import path

from authentication.views import MeView, TokenLoginView

urlpatterns = [
    path("token/", TokenLoginView.as_view(), name="auth-token"),
    path("me/", MeView.as_view(), name="auth-me"),
]
