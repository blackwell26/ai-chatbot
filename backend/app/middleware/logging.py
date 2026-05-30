"""
Structured JSON request/response logging middleware.

Emits one JSON log entry per request to stdout containing:
  - timestamp   (ISO 8601 with milliseconds, UTC)
  - level       ("INFO")
  - session_id  (extracted from request body when available)
  - method      (HTTP method)
  - path        (request path)
  - status_code (HTTP response status code)
  - duration_ms (request duration in milliseconds)
  - retrieval_used (extracted from response body when available)

Message content is explicitly NEVER logged (Requirements 2.10, 10.7).
"""

import json
import sys
import time
from datetime import datetime, timezone
from typing import Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp


class StructuredLoggingMiddleware(BaseHTTPMiddleware):
    """
    Starlette BaseHTTPMiddleware that emits a structured JSON log entry to
    stdout for every HTTP request processed by the application.

    The log entry contains operational metadata only — customer message
    content is never included.
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next) -> Response:
        start_time = time.monotonic()

        # Extract session_id from the request body without retaining message content.
        session_id: Optional[str] = await self._extract_session_id(request)

        # Process the request through the rest of the middleware/handler stack.
        response = await call_next(request)

        duration_ms = round((time.monotonic() - start_time) * 1000)

        # Extract retrieval_used from the response body when available.
        retrieval_used: Optional[bool] = await self._extract_retrieval_used(response)

        now = datetime.now(timezone.utc)
        timestamp = now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"

        log_entry = {
            "timestamp": timestamp,
            "level": "INFO",
            "session_id": session_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
            "retrieval_used": retrieval_used,
        }

        print(json.dumps(log_entry), file=sys.stdout, flush=True)

        return response

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _extract_session_id(self, request: Request) -> Optional[str]:
        """
        Read the request body and extract ``session_id`` if present.

        The body bytes are pushed back onto the request's receive channel so
        that downstream handlers can still read the body normally.  Only the
        ``session_id`` field is retained; all other fields (including the
        customer message) are discarded immediately.
        """
        try:
            body_bytes = await request.body()
            if not body_bytes:
                return None

            payload = json.loads(body_bytes)
            return payload.get("session_id")
        except Exception:
            # Any parse failure (non-JSON body, encoding error, etc.) is
            # silently ignored — logging must never break request processing.
            return None

    async def _extract_retrieval_used(self, response: Response) -> Optional[bool]:
        """
        Attempt to read ``retrieval_used`` from the response body.

        This is a best-effort extraction: if the response body is not JSON,
        or the field is absent, ``None`` is returned.  The response body is
        re-attached so that the client still receives the full response.
        """
        try:
            # StreamingResponse and similar types expose body_iterator.
            # For standard Response objects the body is already buffered.
            body_bytes: bytes = b""

            if hasattr(response, "body"):
                # Standard JSONResponse / Response — body is already buffered.
                body_bytes = response.body  # type: ignore[attr-defined]
            else:
                # Streaming response — consume and re-buffer.
                chunks = []
                async for chunk in response.body_iterator:  # type: ignore[attr-defined]
                    chunks.append(chunk if isinstance(chunk, bytes) else chunk.encode())
                body_bytes = b"".join(chunks)

                # Re-attach the consumed body so the client receives it.
                async def _body_iterator():
                    yield body_bytes

                response.body_iterator = _body_iterator()  # type: ignore[attr-defined]

            if not body_bytes:
                return None

            payload = json.loads(body_bytes)
            value = payload.get("retrieval_used")
            if isinstance(value, bool):
                return value
            return None
        except Exception:
            return None
