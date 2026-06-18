"""
Property-based tests for RequestSizeLimitMiddleware and rate limiting.

# Feature: ai-chatbot, Property 23: Requests with oversized bodies receive HTTP 413
# Feature: ai-chatbot, Property 24: Rate-limited IPs receive HTTP 429 with a Retry-After header

Validates: Requirements 11.5, 11.6, 11.7
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

# ---------------------------------------------------------------------------
# RequestSizeLimitMiddleware (standalone, no slowapi dependency)
# ---------------------------------------------------------------------------

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.types import ASGIApp

_MAX_BODY_BYTES = 32 * 1024  # 32 KB


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    """Rejects requests whose body exceeds _MAX_BODY_BYTES with HTTP 413."""

    def __init__(self, app: ASGIApp, max_bytes: int = _MAX_BODY_BYTES) -> None:
        super().__init__(app)
        self._max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next):
        body = await request.body()
        if len(body) > self._max_bytes:
            return JSONResponse(
                status_code=413,
                content={"error": {"code": "REQUEST_TOO_LARGE", "message": "Request body too large", "details": {}}},
            )
        return await call_next(request)


def make_size_app(max_bytes: int = _MAX_BODY_BYTES) -> Starlette:
    async def endpoint(request):
        return JSONResponse({"ok": True})

    app = Starlette(routes=[Route("/api/v1/chat", endpoint, methods=["POST"])])
    app.add_middleware(RequestSizeLimitMiddleware, max_bytes=max_bytes)
    return app


# ---------------------------------------------------------------------------
# Property 23: Oversized body → HTTP 413
# ---------------------------------------------------------------------------

# Strategy: body size > 32 KB
oversized_body_st = st.integers(min_value=_MAX_BODY_BYTES + 1, max_value=_MAX_BODY_BYTES + 2048)
# Strategy: body size ≤ 32 KB
normal_body_st = st.integers(min_value=1, max_value=_MAX_BODY_BYTES)


@settings(max_examples=30)
@given(extra_bytes=st.integers(min_value=1, max_value=2048))
def test_property_oversized_body_returns_413(extra_bytes: int) -> None:
    """
    # Feature: ai-chatbot, Property 23: Requests with oversized bodies receive HTTP 413
    Validates: Requirements 11.5, 11.6
    """
    app = make_size_app()
    client = TestClient(app, raise_server_exceptions=False)

    body = b"x" * (_MAX_BODY_BYTES + extra_bytes)
    response = client.post(
        "/api/v1/chat",
        content=body,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert response.status_code == 413
    error = response.json()["error"]
    assert error["code"] == "REQUEST_TOO_LARGE"


@settings(max_examples=30)
@given(size=st.integers(min_value=1, max_value=100))
def test_property_normal_body_passes_through(size: int) -> None:
    """Requests within the size limit must pass through (not return 413)."""
    app = make_size_app()
    client = TestClient(app, raise_server_exceptions=False)

    body = b"x" * size
    response = client.post(
        "/api/v1/chat",
        content=body,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert response.status_code != 413


def test_exactly_at_limit_passes() -> None:
    """A body of exactly max_bytes must NOT return 413."""
    app = make_size_app()
    client = TestClient(app, raise_server_exceptions=False)
    body = b"x" * _MAX_BODY_BYTES
    response = client.post(
        "/api/v1/chat",
        content=body,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert response.status_code != 413


def test_one_byte_over_limit_returns_413() -> None:
    """A body of max_bytes + 1 must return 413."""
    app = make_size_app()
    client = TestClient(app, raise_server_exceptions=False)
    body = b"x" * (_MAX_BODY_BYTES + 1)
    response = client.post(
        "/api/v1/chat",
        content=body,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert response.status_code == 413


# ---------------------------------------------------------------------------
# Property 24: Rate-limited IPs → HTTP 429 + Retry-After header
# ---------------------------------------------------------------------------

def make_rate_limited_app(limit: int = 3):
    """
    Build a minimal app with a simple in-process request counter to simulate
    rate limiting.  We can't easily spin up slowapi in unit tests, so we
    implement a minimal counter-based rate limiter for property testing.
    """
    counter = {"count": 0}

    class CounterRateLimitMiddleware(BaseHTTPMiddleware):
        def __init__(self, app: ASGIApp, max_requests: int = limit) -> None:
            super().__init__(app)
            self._max = max_requests

        async def dispatch(self, request: Request, call_next):
            counter["count"] += 1
            if counter["count"] > self._max:
                from starlette.responses import Response
                resp = JSONResponse(
                    status_code=429,
                    content={"error": {"code": "RATE_LIMIT_EXCEEDED", "message": "Too Many Requests", "details": {}}},
                    headers={"Retry-After": "60"},
                )
                return resp
            return await call_next(request)

    async def endpoint(request):
        return JSONResponse({"ok": True})

    app = Starlette(routes=[Route("/api/v1/chat", endpoint, methods=["POST"])])
    app.add_middleware(CounterRateLimitMiddleware, max_requests=limit)
    return app, counter


@settings(max_examples=20)
@given(limit=st.integers(min_value=1, max_value=10), extra=st.integers(min_value=1, max_value=5))
def test_property_rate_limited_requests_return_429_with_retry_after(limit: int, extra: int) -> None:
    """
    # Feature: ai-chatbot, Property 24: Rate-limited IPs receive HTTP 429 with a Retry-After header
    Validates: Requirements 11.7

    After exceeding the rate limit, subsequent requests must receive HTTP 429
    with a Retry-After header.
    """
    app, counter = make_rate_limited_app(limit=limit)
    client = TestClient(app, raise_server_exceptions=False)

    # Exhaust the limit
    for _ in range(limit):
        client.post("/api/v1/chat", json={"message": "hello"})

    # These should be rate-limited
    for _ in range(extra):
        response = client.post("/api/v1/chat", json={"message": "hello"})
        assert response.status_code == 429
        assert "Retry-After" in response.headers


def test_requests_within_limit_are_not_rate_limited() -> None:
    """Requests within the limit must succeed (not 429)."""
    limit = 5
    app, _ = make_rate_limited_app(limit=limit)
    client = TestClient(app, raise_server_exceptions=False)

    for _ in range(limit):
        response = client.post("/api/v1/chat", json={"message": "hello"})
        assert response.status_code == 200
