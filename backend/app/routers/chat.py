"""
Chat router — POST /api/v1/chat

Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.11, 7.1, 7.2
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from app.models.chat import ChatRequest, ChatResponse, ErrorBody, ErrorResponse
from app.services.ollama_client import OllamaClient, OllamaConnectionError, OllamaHTTPError
from app.services.rag_service import RAGService
from app.services.session_store import SessionStore
from app.models.chat import Turn

logger = logging.getLogger(__name__)

router = APIRouter()

_SYSTEM_PROMPT = (
    "You are a helpful customer service agent. "
    "Your role is to assist customers with questions about the company's products and services."
)
_CHAT_TIMEOUT = 30  # seconds


@router.post("/chat", response_model=ChatResponse)
async def chat(request_body: ChatRequest, request: Request) -> ChatResponse:
    """
    Handle a chat turn.

    1. Validate request (handled by Pydantic)
    2. Get/create session
    3. Retrieve RAG context
    4. Generate reply via Ollama
    5. Append turn to session
    6. Return response
    """
    app_state = request.app.state
    session_store: SessionStore = app_state.session_store
    rag_service: RAGService = app_state.rag_service
    ollama_client: OllamaClient = app_state.ollama_client

    # Session management
    entry, history_unavailable = session_store.get_or_create(request_body.session_id)

    # RAG retrieval
    try:
        async with asyncio.timeout(_CHAT_TIMEOUT):
            context_str, retrieval_used, retrieval_skipped, no_context_found = (
                await rag_service.retrieve(request_body.message)
            )

            # Build history from session (use stored history, not request history)
            history = list(entry.history)

            # Generate reply
            reply = await ollama_client.generate(
                system_prompt=_SYSTEM_PROMPT,
                rag_context=context_str,
                history=history,
                message=request_body.message,
                stream=request_body.stream,
            )

            # If streaming, consume the iterator
            if not isinstance(reply, str):
                chunks = []
                async for chunk in reply:
                    chunks.append(chunk)
                reply = "".join(chunks)

    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=ErrorBody(code="INFERENCE_TIMEOUT", message="Request timed out after 30s").model_dump(),
        )
    except OllamaConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail=ErrorBody(code="INFERENCE_UNAVAILABLE", message=str(exc)).model_dump(),
        )
    except OllamaHTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=ErrorBody(code="INFERENCE_UNAVAILABLE", message=str(exc)).model_dump(),
        )
    except Exception as exc:
        logger.exception("Unexpected error during chat: %s", exc)
        raise HTTPException(status_code=503, detail=ErrorBody(code="RETRIEVAL_UNAVAILABLE", message=str(exc)).model_dump())

    # Persist turns
    session_store.append_turn(entry.session_id, Turn(role="user", content=request_body.message))
    session_store.append_turn(entry.session_id, Turn(role="assistant", content=reply))

    return ChatResponse(
        session_id=entry.session_id,
        reply=reply,
        retrieval_used=retrieval_used,
        retrieval_skipped=retrieval_skipped,
        no_context_found=no_context_found,
        history_unavailable=history_unavailable,
    )
