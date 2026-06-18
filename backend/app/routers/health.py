"""
Health check router — GET /api/v1/health

Requirements: 2.6, 2.7
"""

from __future__ import annotations

import asyncio
import logging
import time

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.config import settings
from app.models.chat import DependencyStatus, HealthResponse

logger = logging.getLogger(__name__)

router = APIRouter()

_PROBE_TIMEOUT = 5  # seconds


async def _probe_ollama() -> DependencyStatus:
    import httpx
    start = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT) as client:
            url = f"http://{settings.ollama_host}:{settings.ollama_port}/api/tags"
            resp = await client.get(url)
            latency_ms = round((time.monotonic() - start) * 1000, 1)
            if resp.status_code < 500:
                return DependencyStatus(name="ollama", status="ok", latency_ms=latency_ms)
            return DependencyStatus(name="ollama", status="unreachable")
    except Exception:
        return DependencyStatus(name="ollama", status="unreachable")


async def _probe_qdrant() -> DependencyStatus:
    import httpx
    start = time.monotonic()
    try:
        qdrant_url = settings.qdrant_url or "http://qdrant:6333"
        async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT) as client:
            resp = await client.get(f"{qdrant_url}/healthz")
            latency_ms = round((time.monotonic() - start) * 1000, 1)
            if resp.status_code < 500:
                return DependencyStatus(name="qdrant", status="ok", latency_ms=latency_ms)
            return DependencyStatus(name="qdrant", status="unreachable")
    except Exception:
        return DependencyStatus(name="qdrant", status="unreachable")


@router.get("/health", response_model=HealthResponse)
async def health() -> JSONResponse:
    """Probe all downstream dependencies and return aggregate health status."""
    ollama_status, qdrant_status = await asyncio.gather(
        _probe_ollama(), _probe_qdrant()
    )

    deps = [ollama_status, qdrant_status]
    all_ok = all(d.status == "ok" for d in deps)
    overall = "ok" if all_ok else "degraded"
    status_code = 200 if all_ok else 503

    body = HealthResponse(status=overall, dependencies=deps)
    return JSONResponse(content=body.model_dump(), status_code=status_code)
