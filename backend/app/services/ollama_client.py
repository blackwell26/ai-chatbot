"""
Async Ollama client wrapper for the AI Chatbot API Gateway.

Wraps the official ``ollama.AsyncClient`` to provide:
- Prompt construction in the required order:
    1. System prompt (hardcoded role definition)
    2. RAG context block (numbered chunks with source citations)
    3. Conversation history (up to ``max_turns``, oldest-first)
    4. Current user message
- Context window overflow management (token estimation via ``len(text) // 4``)
- Typed error taxonomy:
    - ``OllamaConnectionError``  — TCP-level connection failure
    - ``OllamaHTTPError``        — non-200 HTTP response from Ollama
    - ``asyncio.TimeoutError``   — request exceeded the configured timeout

Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9
"""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator, List, Union

import ollama

from app.models.chat import Turn

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# llama3.2 context window in tokens (128k)
_LLAMA32_CONTEXT_WINDOW: int = 128_000

# Conservative token estimator: 1 token ≈ 4 characters
_CHARS_PER_TOKEN: int = 4

# Hardcoded system prompt (Requirement 3.2)
_SYSTEM_PROMPT: str = (
    "You are a helpful customer service agent. "
    "Your role is to assist customers with questions about the company's products and services. "
    "Only answer questions that are directly related to the company's products and services. "
    "If a question is outside this scope, politely inform the customer that you can only help "
    "with product and service-related enquiries."
)


# ---------------------------------------------------------------------------
# Custom exceptions (Requirement 3.6, 3.7)
# ---------------------------------------------------------------------------


class OllamaConnectionError(Exception):
    """
    Raised when the Ollama server cannot be reached at the TCP level.

    This covers connection-refused and network-unreachable conditions.
    The API_Gateway maps this to HTTP 503.
    """

    def __init__(self, message: str, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.cause = cause


class OllamaHTTPError(Exception):
    """
    Raised when the Ollama server returns a non-200 HTTP response.

    ``status_code`` carries the original HTTP status so the API_Gateway can
    propagate it faithfully (Requirement 3.6).
    """

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"Ollama HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message


# ---------------------------------------------------------------------------
# Token estimation helper
# ---------------------------------------------------------------------------


def _estimate_tokens(text: str) -> int:
    """Estimate token count using the simple heuristic: 1 token ≈ 4 characters."""
    return len(text) // _CHARS_PER_TOKEN


# ---------------------------------------------------------------------------
# Module-level prompt builder (used by both OllamaClient and tests)
# ---------------------------------------------------------------------------


def _build_prompt_with_system(
    system_prompt: str,
    rag_context: str,
    history: List[Turn],
    message: str,
) -> str:
    """
    Assemble the full prompt string in the required order:

    1. System prompt
    2. RAG context block (if non-empty)
    3. Conversation history (oldest-first)
    4. Current user message
    """
    parts: List[str] = [system_prompt]

    if rag_context.strip():
        parts.append(rag_context.strip())

    for turn in history:
        role_label = "User" if turn.role == "user" else "Assistant"
        parts.append(f"{role_label}: {turn.content}")

    parts.append(f"User: {message}")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# OllamaClient
# ---------------------------------------------------------------------------


class OllamaClient:
    """
    Async wrapper around ``ollama.AsyncClient``.

    Instantiated once at application startup with connection parameters read
    from ``Settings``.  The ``generate`` method constructs the full prompt,
    manages context window overflow, and delegates to the underlying async
    client.

    Args:
        host:       Ollama server hostname (e.g. ``"192.168.1.88"``).
        port:       Ollama server port (e.g. ``11434``).
        model:      Model name for generation (e.g. ``"llama3.2"``).
        timeout:    Request timeout in seconds (Requirement 3.9).
        max_turns:  Maximum number of history turns to include in the prompt
                    (Requirement 3.4).  Oldest turns are dropped first when
                    the history exceeds this limit.
    """

    def __init__(
        self,
        host: str,
        port: int,
        model: str,
        timeout: int,
        max_turns: int,
    ) -> None:
        self._model = model
        self._timeout = timeout
        self._max_turns = max_turns
        base_url = f"http://{host}:{port}"
        self._client = ollama.AsyncClient(host=base_url)
        logger.info(
            "OllamaClient initialised — host=%s port=%d model=%s timeout=%ds max_turns=%d",
            host,
            port,
            model,
            timeout,
            max_turns,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def generate(
        self,
        system_prompt: str,
        rag_context: str,
        history: List[Turn],
        message: str,
        stream: bool = False,
    ) -> Union[str, AsyncIterator[str]]:
        """
        Generate a reply from the Ollama LLM.

        Prompt construction order (Requirements 3.2, 3.3, 3.4):
        1. ``system_prompt`` — role definition passed by the caller (or the
           hardcoded default when the caller passes an empty string).
        2. ``rag_context``   — pre-formatted RAG context block.
        3. ``history``       — up to ``max_turns`` turns, oldest-first.
        4. ``message``       — the current user message.

        Context window overflow (Requirement 3.5): if the estimated token
        count of the assembled prompt exceeds the llama3.2 context window
        (128k tokens), the oldest turns are removed one at a time until the
        estimate fits.

        Args:
            system_prompt: Role/instruction text.  When empty the hardcoded
                           ``_SYSTEM_PROMPT`` constant is used.
            rag_context:   Pre-formatted RAG context block (may be empty).
            history:       Ordered conversation history (oldest first).
            message:       The current user message.
            stream:        When ``True`` returns an async iterator of token
                           chunks; when ``False`` returns the complete reply
                           string (Requirement 3.8).

        Returns:
            The complete reply string (``stream=False``) or an async iterator
            of string chunks (``stream=True``).

        Raises:
            OllamaConnectionError: TCP-level connection failure (Req. 3.7).
            OllamaHTTPError:       Non-200 HTTP response from Ollama (Req. 3.6).
            asyncio.TimeoutError:  Request exceeded ``timeout`` seconds (Req. 3.9).
        """
        effective_system = system_prompt.strip() if system_prompt.strip() else _SYSTEM_PROMPT

        # Enforce max_turns limit before overflow trimming
        trimmed_history = list(history[-self._max_turns :]) if self._max_turns > 0 else []

        # Context window overflow: remove oldest turns one at a time (Req. 3.5)
        trimmed_history = self._trim_to_context_window(
            effective_system, rag_context, trimmed_history, message
        )

        prompt = _build_prompt_with_system(effective_system, rag_context, trimmed_history, message)

        logger.debug(
            "Sending prompt to Ollama — model=%s stream=%s estimated_tokens=%d turns=%d",
            self._model,
            stream,
            _estimate_tokens(prompt),
            len(trimmed_history),
        )

        if stream:
            # For streaming, return an async generator that applies the timeout
            # per-chunk via asyncio.timeout on the overall iteration.
            return self._stream_response(prompt)
        else:
            return await self._complete_response(prompt)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _trim_to_context_window(
        self,
        system_prompt: str,
        rag_context: str,
        history: List[Turn],
        message: str,
    ) -> List[Turn]:
        """
        Remove oldest turns one at a time until the estimated token count of
        the assembled prompt fits within the context window (Requirement 3.5).
        """
        working_history = list(history)
        while working_history:
            prompt = _build_prompt_with_system(system_prompt, rag_context, working_history, message)
            if _estimate_tokens(prompt) <= _LLAMA32_CONTEXT_WINDOW:
                break
            removed = working_history.pop(0)
            logger.debug(
                "Context window overflow — removed oldest turn (role=%s, chars=%d)",
                removed.role,
                len(removed.content),
            )
        else:
            # Even with empty history, check the prompt still fits
            prompt = _build_prompt_with_system(system_prompt, rag_context, [], message)
            if _estimate_tokens(prompt) > _LLAMA32_CONTEXT_WINDOW:
                logger.warning(
                    "Prompt without history still exceeds context window (%d estimated tokens)",
                    _estimate_tokens(prompt),
                )
        return working_history

    async def _complete_response(self, prompt: str) -> str:
        """Request a non-streaming completion and return the full reply text."""
        try:
            async with asyncio.timeout(self._timeout):
                response = await self._client.generate(
                    model=self._model,
                    prompt=prompt,
                    stream=False,
                )
            return response.response
        except asyncio.TimeoutError:
            logger.warning("Ollama request timed out after %ds", self._timeout)
            raise
        except (ConnectionRefusedError, ConnectionError, OSError) as exc:
            logger.error("Ollama TCP connection failed: %s", exc)
            raise OllamaConnectionError(
                f"Cannot connect to Ollama server: {exc}", cause=exc
            ) from exc
        except ollama.ResponseError as exc:
            logger.error("Ollama HTTP error: status=%s message=%s", exc.status_code, exc.error)
            raise OllamaHTTPError(exc.status_code, exc.error) from exc

    async def _stream_response(self, prompt: str) -> AsyncIterator[str]:
        """
        Async generator that yields token chunks from a streaming Ollama
        response (Requirement 3.8).

        The overall streaming session is bounded by ``self._timeout`` seconds.
        """
        try:
            async with asyncio.timeout(self._timeout):
                async for chunk in await self._client.generate(
                    model=self._model,
                    prompt=prompt,
                    stream=True,
                ):
                    token = chunk.response
                    if token:
                        yield token
        except asyncio.TimeoutError:
            logger.warning("Ollama streaming request timed out after %ds", self._timeout)
            raise
        except (ConnectionRefusedError, ConnectionError, OSError) as exc:
            logger.error("Ollama TCP connection failed: %s", exc)
            raise OllamaConnectionError(
                f"Cannot connect to Ollama server: {exc}", cause=exc
            ) from exc
        except ollama.ResponseError as exc:
            logger.error("Ollama HTTP error: status=%s message=%s", exc.status_code, exc.error)
            raise OllamaHTTPError(exc.status_code, exc.error) from exc
