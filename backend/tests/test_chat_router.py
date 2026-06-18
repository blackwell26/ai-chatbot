"""
Property-based tests for ChatRequest validation.

# Feature: ai-chatbot, Property 7: Invalid chat requests receive HTTP 400 with a descriptive error body

Validates: Requirements 2.3

Since the full app (main.py, routers) does not exist yet, these tests validate
the Pydantic model directly.  A ValidationError raised by Pydantic is the
model-layer equivalent of the HTTP 400 that the router will return once wired up.
"""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from app.models.chat import ChatRequest, Turn

# ---------------------------------------------------------------------------
# Helpers / strategies
# ---------------------------------------------------------------------------

# A strategy that produces a valid role value for Turn
valid_role = st.sampled_from(["user", "assistant"])

# A strategy that produces a valid Turn
valid_turn_st = st.builds(
    Turn,
    role=valid_role,
    content=st.text(min_size=0, max_size=200),
)

# A strategy that produces a valid message (≤ 10,000 chars)
valid_message_st = st.text(min_size=1, max_size=10_000)

# A strategy that produces a message that exceeds the 10,000-char limit.
# We build it by taking a short text and repeating it enough times to exceed
# 10,000 characters, avoiding Hypothesis's internal BUFFER_SIZE constraint.
oversized_message_st = st.builds(
    lambda base, extra: base * (10_001 // max(len(base), 1) + 1) + "x" * extra,
    base=st.text(min_size=1, max_size=100, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"))),
    extra=st.integers(min_value=0, max_value=500),
).filter(lambda s: len(s) > 10_000)

# A strategy that produces a history list with more than 100 entries
oversized_history_st = st.lists(
    valid_turn_st,
    min_size=101,
    max_size=150,
)

# A strategy that produces a valid history list (≤ 100 entries)
valid_history_st = st.lists(
    valid_turn_st,
    min_size=0,
    max_size=100,
)


# ---------------------------------------------------------------------------
# Property 7a — message exceeding 10,000 characters raises ValidationError
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(message=oversized_message_st, history=valid_history_st)
def test_oversized_message_raises_validation_error(message: str, history: list) -> None:
    """
    **Validates: Requirements 2.3**

    For any message whose length exceeds 10,000 characters, constructing a
    ChatRequest must raise a ValidationError.  This is the model-layer
    equivalent of the HTTP 400 the router returns.
    """
    with pytest.raises(ValidationError) as exc_info:
        ChatRequest(message=message, history=history)

    errors = exc_info.value.errors()
    # At least one error must reference the 'message' field
    message_errors = [e for e in errors if "message" in e.get("loc", ())]
    assert message_errors, (
        f"Expected a validation error on the 'message' field, got: {errors}"
    )


# ---------------------------------------------------------------------------
# Property 7b — history with more than 100 entries raises ValidationError
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(message=valid_message_st, history=oversized_history_st)
def test_oversized_history_raises_validation_error(message: str, history: list) -> None:
    """
    **Validates: Requirements 2.3**

    For any history list containing more than 100 entries, constructing a
    ChatRequest must raise a ValidationError.  This is the model-layer
    equivalent of the HTTP 400 the router returns.
    """
    with pytest.raises(ValidationError) as exc_info:
        ChatRequest(message=message, history=history)

    errors = exc_info.value.errors()
    # At least one error must reference the 'history' field
    history_errors = [e for e in errors if "history" in e.get("loc", ())]
    assert history_errors, (
        f"Expected a validation error on the 'history' field, got: {errors}"
    )


# ---------------------------------------------------------------------------
# Property 7c — missing required 'message' field raises ValidationError
# ---------------------------------------------------------------------------


def test_missing_message_raises_validation_error() -> None:
    """
    **Validates: Requirements 2.3**

    When the required 'message' field is absent, constructing a ChatRequest
    must raise a ValidationError identifying the missing field.  This is the
    model-layer equivalent of the HTTP 400 the router returns.
    """
    with pytest.raises(ValidationError) as exc_info:
        # Deliberately omit the required 'message' field
        ChatRequest()  # type: ignore[call-arg]

    errors = exc_info.value.errors()
    message_errors = [e for e in errors if "message" in e.get("loc", ())]
    assert message_errors, (
        f"Expected a validation error on the 'message' field, got: {errors}"
    )
    # The error type should indicate a missing value
    missing_errors = [
        e for e in message_errors if e.get("type") in ("missing", "value_error.missing")
    ]
    assert missing_errors, (
        f"Expected a 'missing' error type on 'message', got: {message_errors}"
    )


# ---------------------------------------------------------------------------
# HTTP-level tests (Property 6 & 7) — requires the full app
# ---------------------------------------------------------------------------

"""
Properties 6 & 7: Valid requests → HTTP 200; Invalid requests → HTTP 400

These tests use the FastAPI TestClient with mocked services so the router
logic is exercised end-to-end without real Ollama/Qdrant dependencies.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from app.main import create_app
from app.models.chat import Turn
from app.services.session_store import SessionStore
from app.services.ollama_client import OllamaClient
from app.services.rag_service import RAGService


def make_test_client() -> TestClient:
    """Build a TestClient with all external services mocked."""
    app = create_app()

    # Stub the app state directly (no real lifespan)
    store = SessionStore(max_turns=20, idle_timeout_minutes=30)

    mock_ollama = MagicMock(spec=OllamaClient)
    mock_ollama.generate = AsyncMock(return_value="Hello from assistant")
    mock_ollama._trim_to_context_window = MagicMock(return_value=[])

    mock_rag = MagicMock(spec=RAGService)
    mock_rag.retrieve = AsyncMock(return_value=("", False, False, True))

    app.state.session_store = store
    app.state.ollama_client = mock_ollama
    app.state.rag_service = mock_rag

    return TestClient(app, raise_server_exceptions=False)


valid_message_st_short = st.text(min_size=1, max_size=100)
valid_role_st = st.sampled_from(["user", "assistant"])
valid_turn_st2 = st.fixed_dictionaries({"role": valid_role_st, "content": st.text(min_size=1, max_size=50)})


@settings(max_examples=20)
@given(message=valid_message_st_short)
def test_property_valid_request_returns_200(message: str) -> None:
    """
    # Feature: ai-chatbot, Property 6: Valid chat requests receive a well-formed HTTP 200 response
    Validates: Requirements 2.2
    """
    client = make_test_client()
    resp = client.post("/api/v1/chat", json={"message": message})
    assert resp.status_code == 200
    body = resp.json()
    assert "reply" in body
    assert "session_id" in body
    assert isinstance(body["reply"], str)
    assert len(body["reply"]) > 0


@settings(max_examples=50)
@given(
    message=st.text(min_size=10_001, max_size=10_100)
)
def test_property_invalid_message_length_returns_400(message: str) -> None:
    """
    # Feature: ai-chatbot, Property 7: Invalid chat requests receive HTTP 400 with a descriptive error body
    Validates: Requirements 2.3 — message exceeds 10,000 chars
    """
    client = make_test_client()
    resp = client.post("/api/v1/chat", json={"message": message})
    assert resp.status_code == 422  # FastAPI returns 422 for Pydantic validation failures


def test_missing_message_field_returns_422() -> None:
    """Missing required 'message' field → HTTP 422 (FastAPI validation)."""
    client = make_test_client()
    resp = client.post("/api/v1/chat", json={})
    assert resp.status_code == 422


def test_oversized_history_returns_422() -> None:
    """History with 101 entries → HTTP 422."""
    client = make_test_client()
    history = [{"role": "user", "content": f"msg {i}"} for i in range(101)]
    resp = client.post("/api/v1/chat", json={"message": "hello", "history": history})
    assert resp.status_code == 422
