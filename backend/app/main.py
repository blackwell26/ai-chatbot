"""
FastAPI application factory.

Registers:
- CORSMiddleware
- RequestSizeLimitMiddleware (32 KB limit → HTTP 413)
- slowapi rate limiter (60 req/min per IP → HTTP 429)
- StructuredLoggingMiddleware
- PromptInjectionMiddleware
- Prometheus metrics endpoint
- Lifespan: starts/stops session eviction background task

Requirements: 2.9, 2.8, 11.5, 11.6, 11.7
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from app.config import settings
from app.middleware.logging import StructuredLoggingMiddleware
from app.middleware.security import PromptInjectionMiddleware
from app.models.chat import ErrorBody
from app.routers import chat as chat_router
from app.routers import health as health_router
from app.services.embedding_service import EmbeddingService
from app.services.ollama_client import OllamaClient
from app.services.session_store import SessionStore

from qdrant_client import AsyncQdrantClient
from app.services.rag_service import RAGService

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

chatbot_requests_total = Counter(
    "chatbot_requests_total",
    "Total chat requests",
    ["status_code"],
)
chatbot_request_duration_seconds = Histogram(
    "chatbot_request_duration_seconds",
    "Request duration in seconds",
    ["endpoint"],
)
chatbot_active_sessions = Gauge(
    "chatbot_active_sessions",
    "Number of active sessions",
)
chatbot_rag_retrieval_duration_seconds = Histogram(
    "chatbot_rag_retrieval_duration_seconds",
    "RAG retrieval duration in seconds",
)

# ---------------------------------------------------------------------------
# Request size limit middleware
# ---------------------------------------------------------------------------

_MAX_BODY_BYTES = 32 * 1024  # 32 KB


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: ASGIApp, max_bytes: int = _MAX_BODY_BYTES) -> None:
        super().__init__(app)
        self._max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next):
        body = await request.body()
        if len(body) > self._max_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "code": "REQUEST_TOO_LARGE",
                        "message": f"Request body exceeds the {self._max_bytes // 1024} KB limit",
                        "details": {},
                    }
                },
            )
        return await call_next(request)


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------

limiter = Limiter(key_func=get_remote_address, default_limits=[settings.rate_limit])

# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialise shared services on startup
    app.state.session_store = SessionStore(
        max_turns=settings.session_max_turns,
        idle_timeout_minutes=settings.session_idle_timeout_minutes,
    )
    app.state.session_store.start_background_task()

    app.state.ollama_client = OllamaClient(
        host=settings.ollama_host,
        port=settings.ollama_port,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout,
        max_turns=settings.session_max_turns,
    )

    app.state.embedding_service = EmbeddingService()

    qdrant_url = settings.qdrant_url or "http://qdrant:6333"
    app.state.qdrant_client = AsyncQdrantClient(url=qdrant_url)

    app.state.rag_service = RAGService(
        embedding_service=app.state.embedding_service,
        qdrant_client=app.state.qdrant_client,
    )

    yield

    # Shutdown
    app.state.session_store.stop_background_task()
    await app.state.qdrant_client.close()


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    app = FastAPI(title="AI Chatbot API Gateway", lifespan=lifespan)

    # Rate limiter setup
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    # Middleware (applied bottom-up in registration order)
    app.add_middleware(StructuredLoggingMiddleware)
    app.add_middleware(PromptInjectionMiddleware)
    app.add_middleware(RequestSizeLimitMiddleware)
    app.add_middleware(SlowAPIMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.cors_origin],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routers
    app.include_router(chat_router.router, prefix="/api/v1")
    app.include_router(health_router.router, prefix="/api/v1")

    # Prometheus metrics endpoint
    @app.get("/metrics", include_in_schema=False)
    async def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
