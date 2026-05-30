"""
Pydantic v2 models for the AI Chatbot API Gateway.

Covers:
- Turn              — a single conversation turn (role + content)
- ChatRequest       — incoming chat request
- ChatResponse      — outgoing chat response
- DependencyStatus  — status of a single downstream dependency
- HealthResponse    — overall health check response
- ErrorBody         — error detail body
- ErrorResponse     — error envelope wrapping ErrorBody
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Conversation primitives
# ---------------------------------------------------------------------------


class Turn(BaseModel):
    """A single conversation turn — either a user message or an assistant reply."""

    role: Literal["user", "assistant"]
    content: str


# ---------------------------------------------------------------------------
# Chat endpoint models
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """
    Incoming request body for POST /api/v1/chat.

    Validation rules (Requirements 2.3):
    - ``message`` must not exceed 10,000 characters.
    - ``history`` must not contain more than 100 entries.
    - ``session_id`` is optional; when absent the API_Gateway generates a new UUID v4.
    - ``stream`` controls whether the Ollama_Client requests a streaming response
      (Requirement 3.8); defaults to False.
    """

    session_id: Optional[str] = None
    message: str = Field(..., max_length=10_000)
    history: List[Turn] = Field(default_factory=list, max_length=100)
    stream: bool = False


class ChatResponse(BaseModel):
    """
    Outgoing response body for POST /api/v1/chat.

    ``session_id`` is always present — either echoed from the request or freshly
    generated (Requirement 7.1).  The optional boolean flags communicate degraded
    pipeline states to the Chat_UI without raising an error status.
    """

    session_id: str
    reply: str
    retrieval_used: bool
    retrieval_skipped: bool = False
    no_context_found: bool = False
    history_unavailable: bool = False


# ---------------------------------------------------------------------------
# Health endpoint models
# ---------------------------------------------------------------------------


class DependencyStatus(BaseModel):
    """
    Status of a single downstream dependency as reported by GET /api/v1/health.

    ``latency_ms`` is populated when the dependency responded within the probe
    timeout; it is None when the dependency was unreachable.
    """

    name: str
    status: Literal["ok", "unreachable"]
    latency_ms: Optional[float] = None


class HealthResponse(BaseModel):
    """
    Overall health check response for GET /api/v1/health.

    ``status`` is ``"ok"`` when all dependencies are reachable (HTTP 200) and
    ``"degraded"`` when at least one dependency is unreachable (HTTP 503),
    per Requirements 2.6 and 2.7.
    """

    status: Literal["ok", "degraded"]
    dependencies: List[DependencyStatus]


# ---------------------------------------------------------------------------
# Error envelope models
# ---------------------------------------------------------------------------


class ErrorBody(BaseModel):
    """
    Structured error detail returned inside every non-2xx response body.

    ``code`` is one of the error codes defined in the design's error catalogue
    (e.g. ``VALIDATION_ERROR``, ``INFERENCE_UNAVAILABLE``).
    ``details`` carries any additional context (e.g. field-level validation
    failures from Pydantic).
    """

    code: str
    message: str
    details: dict = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """
    Top-level error envelope.  All non-2xx responses from the API_Gateway use
    this shape so that clients can reliably parse error information.

    Example::

        {
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "message exceeds maximum length of 10000 characters",
                "details": {}
            }
        }
    """

    error: ErrorBody
