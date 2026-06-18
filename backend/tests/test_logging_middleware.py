"""
Property-based tests for StructuredLoggingMiddleware.

# Feature: ai-chatbot, Property 8: Request logs contain required fields and exclude message content

Validates: Requirements 2.10
"""

from __future__ import annotations

import io
import json
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from starlette.testclient import TestClient
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.middleware.logging import StructuredLoggingMiddleware


def make_app(response_body: dict | None = None) -> Starlette:
    """Build a minimal Starlette app with the logging middleware attached."""

    async def chat_endpoint(request):
        body = response_body or {"session_id": "test-sid", "reply": "hi", "retrieval_used": True}
        return JSONResponse(body)

    async def other_endpoint(request):
        return JSONResponse({"ok": True})

    app = Starlette(routes=[
        Route("/api/v1/chat", chat_endpoint, methods=["POST"]),
        Route("/other", other_endpoint, methods=["GET"]),
    ])
    app.add_middleware(StructuredLoggingMiddleware)
    return app


# ---------------------------------------------------------------------------
# Property 8 — logs contain required fields, exclude message content
# ---------------------------------------------------------------------------

REQUIRED_LOG_FIELDS = {"timestamp", "level", "session_id", "method", "path", "status_code", "duration_ms", "retrieval_used"}

valid_message_st = st.text(min_size=1, max_size=500)
valid_session_id_st = st.one_of(st.none(), st.uuids().map(str))


@settings(max_examples=50)
@given(
    message=valid_message_st,
    session_id=valid_session_id_st,
)
def test_property_logs_contain_required_fields_and_exclude_message(message: str, session_id) -> None:
    """
    # Feature: ai-chatbot, Property 8: Request logs contain required fields and exclude message content
    Validates: Requirements 2.10
    """
    app = make_app({"session_id": session_id or "new-sid", "reply": "hello", "retrieval_used": False})
    captured = io.StringIO()

    with patch("sys.stdout", captured):
        client = TestClient(app, raise_server_exceptions=False)
        body = {"message": message}
        if session_id:
            body["session_id"] = session_id
        client.post("/api/v1/chat", json=body)

    output = captured.getvalue().strip()
    assert output, "Expected at least one log line"

    log_entry = json.loads(output.split("\n")[-1])

    # All required fields present
    for field in REQUIRED_LOG_FIELDS:
        assert field in log_entry, f"Missing required log field: {field}"

    # Message content must NOT appear in the log
    log_str = json.dumps(log_entry)
    # Only check if message is non-trivial and not a substring of known field values
    if len(message) > 5:
        assert message not in log_str, "Customer message content leaked into log entry"


@settings(max_examples=30)
@given(message=valid_message_st)
def test_property_log_status_code_matches_response(message: str) -> None:
    """Log entry status_code must match the actual HTTP response status code."""
    app = make_app({"session_id": "sid", "reply": "ok", "retrieval_used": True})
    captured = io.StringIO()

    with patch("sys.stdout", captured):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post("/api/v1/chat", json={"message": message})

    output = captured.getvalue().strip()
    log_entry = json.loads(output.split("\n")[-1])
    assert log_entry["status_code"] == response.status_code


def test_log_duration_ms_is_non_negative() -> None:
    """duration_ms must be a non-negative integer."""
    app = make_app()
    captured = io.StringIO()

    with patch("sys.stdout", captured):
        client = TestClient(app, raise_server_exceptions=False)
        client.post("/api/v1/chat", json={"message": "hello"})

    log_entry = json.loads(captured.getvalue().strip())
    assert isinstance(log_entry["duration_ms"], int)
    assert log_entry["duration_ms"] >= 0


def test_log_method_and_path_correct() -> None:
    """Log must record correct HTTP method and path."""
    app = make_app()
    captured = io.StringIO()

    with patch("sys.stdout", captured):
        client = TestClient(app, raise_server_exceptions=False)
        client.post("/api/v1/chat", json={"message": "test"})

    log_entry = json.loads(captured.getvalue().strip())
    assert log_entry["method"] == "POST"
    assert log_entry["path"] == "/api/v1/chat"
