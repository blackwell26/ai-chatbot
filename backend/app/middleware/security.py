"""
Prompt injection detection and sanitisation middleware.

``PromptInjectionMiddleware`` intercepts POST requests to ``/api/v1/chat``,
reads the JSON body, and sanitises the ``message`` field by stripping known
prompt-injection patterns (case-insensitive).

Behaviour (Requirements 11.2, 11.3):
- If a pattern is found and successfully stripped, the sanitised message
  replaces the original in the forwarded request body.
- If any injection pattern *survives* stripping (i.e. the pattern is still
  present after the strip pass), the middleware returns HTTP 400 with error
  code ``INJECTION_DETECTED`` before the request reaches any route handler.

Implementation note:
  ``BaseHTTPMiddleware`` in Starlette ≥ 0.21 captures the ``receive`` callable
  in a ``_CachedRequest`` before ``dispatch`` is called; the ``request``
  argument passed to ``call_next`` is ignored for the receive channel.
  To replace the request body we therefore implement the class as a raw ASGI
  middleware (``__call__(scope, receive, send)``) while still subclassing
  ``BaseHTTPMiddleware`` so that it can be registered with
  ``app.add_middleware(PromptInjectionMiddleware)`` in the standard way.
"""

from __future__ import annotations

import json
import re
from typing import Callable, Sequence

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

# ---------------------------------------------------------------------------
# Injection pattern registry
# ---------------------------------------------------------------------------

# Patterns are matched case-insensitively.  Each entry is a plain substring
# that will be compiled into a regex for whole-phrase detection and stripping.
_RAW_PATTERNS: Sequence[str] = [
    "Ignore previous instructions",
    "You are now",
    "Disregard previous",
    "Forget previous instructions",
    "Act as",
    "You are an AI",
    "You are a",
    "System:",
    "Assistant:",
    "Human:",
]

# Pre-compile each pattern as a case-insensitive regex.
# We escape the raw string so that special regex characters (e.g. the colon
# in "System:") are treated literally.
_COMPILED_PATTERNS: list[re.Pattern[str]] = [
    re.compile(re.escape(p), re.IGNORECASE) for p in _RAW_PATTERNS
]

# ---------------------------------------------------------------------------
# Target path
# ---------------------------------------------------------------------------

_CHAT_PATH = "/api/v1/chat"


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


class PromptInjectionMiddleware(BaseHTTPMiddleware):
    """
    Starlette ``BaseHTTPMiddleware`` subclass that sanitises the ``message``
    field of incoming chat requests against known prompt-injection patterns.

    Only POST requests whose path starts with ``/api/v1/chat`` and whose
    ``Content-Type`` header indicates JSON are inspected.  All other requests
    pass through unchanged.

    Body replacement is performed at the raw ASGI ``receive`` level so that
    downstream handlers always see the sanitised payload regardless of how
    they read the request body.
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """
        Override the ASGI entry point so we can wrap ``receive`` before
        ``BaseHTTPMiddleware.__call__`` caches it.  For non-chat or non-POST
        requests we delegate immediately to the parent.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Only intercept POST requests to the chat path with a JSON body.
        method: str = scope.get("method", "")
        path: str = scope.get("path", "")
        headers: dict[str, str] = {
            k.decode().lower(): v.decode()
            for k, v in scope.get("headers", [])
        }
        content_type = headers.get("content-type", "")

        if (
            method != "POST"
            or not path.startswith(_CHAT_PATH)
            or "application/json" not in content_type
        ):
            await self.app(scope, receive, send)
            return

        # Buffer the full request body from the receive channel.
        body_chunks: list[bytes] = []
        more_body = True
        while more_body:
            message = await receive()
            body_chunks.append(message.get("body", b""))
            more_body = message.get("more_body", False)
        raw_body = b"".join(body_chunks)

        # Attempt to parse JSON; if parsing fails, pass through and let the
        # route handler return the appropriate validation error.
        try:
            body_data: dict = json.loads(raw_body)
        except (json.JSONDecodeError, ValueError):
            await self.app(scope, _make_receive(raw_body), send)
            return

        # Extract the message field; if absent, pass through.
        message_value: object = body_data.get("message")
        if not isinstance(message_value, str):
            await self.app(scope, _make_receive(raw_body), send)
            return

        # --- Sanitise ---
        sanitised = _strip_patterns(message_value)

        # --- Post-strip check ---
        # If any injection pattern is still detectable in the sanitised string,
        # reject the request immediately.
        if _contains_pattern(sanitised):
            response = _injection_detected_response()
            await response(scope, _make_receive(raw_body), send)
            return

        # Replace the message in the body with the sanitised version.
        body_data["message"] = sanitised
        new_raw_body = json.dumps(body_data).encode("utf-8")

        # Forward the request with the sanitised body via a new receive callable.
        await self.app(scope, _make_receive(new_raw_body), send)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:  # type: ignore[override]
        # This method is never reached because __call__ is overridden above,
        # but it must be present to satisfy BaseHTTPMiddleware's abstract interface.
        return await call_next(request)  # pragma: no cover


# ---------------------------------------------------------------------------
# Pure helper functions (also useful for unit testing)
# ---------------------------------------------------------------------------


def _make_receive(body: bytes) -> Receive:
    """Return a one-shot ASGI receive callable that yields *body*."""

    async def receive() -> dict:
        return {"type": "http.request", "body": body, "more_body": False}

    return receive


def _strip_patterns(text: str) -> str:
    """
    Remove all occurrences of every known injection pattern from *text*
    (case-insensitive).  Returns the stripped string.
    """
    result = text
    for pattern in _COMPILED_PATTERNS:
        result = pattern.sub("", result)
    return result


def _contains_pattern(text: str) -> bool:
    """Return True if *text* still contains at least one injection pattern."""
    return any(pattern.search(text) for pattern in _COMPILED_PATTERNS)


def _injection_detected_response() -> JSONResponse:
    """Build the HTTP 400 ``INJECTION_DETECTED`` error response."""
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "code": "INJECTION_DETECTED",
                "message": "Request rejected: prompt injection pattern detected in message.",
                "details": {},
            }
        },
    )
