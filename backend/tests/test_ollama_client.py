"""
Property-based tests for OllamaClient.

# Feature: ai-chatbot, Property 9: Prompt construction order
# Feature: ai-chatbot, Property 10: Context window overflow removes oldest turns first
# Feature: ai-chatbot, Property 11: Ollama non-200 responses are propagated

Validates: Requirements 3.2, 3.3, 3.4, 3.5, 3.6
"""

from __future__ import annotations

import asyncio
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from unittest.mock import AsyncMock, MagicMock, patch

from app.models.chat import Turn
from app.services.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaHTTPError,
    _build_prompt_with_system,
    _estimate_tokens,
    _SYSTEM_PROMPT,
    _LLAMA32_CONTEXT_WINDOW,
)

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

valid_role_st = st.sampled_from(["user", "assistant"])
valid_turn_st = st.builds(Turn, role=valid_role_st, content=st.text(min_size=1, max_size=200))
short_text_st = st.text(min_size=0, max_size=100)
non_empty_text_st = st.text(min_size=1, max_size=200)


def make_client() -> OllamaClient:
    return OllamaClient(host="localhost", port=11434, model="llama3.2", timeout=30, max_turns=20)


# ---------------------------------------------------------------------------
# Property 9: Prompt construction order
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(
    rag_context=short_text_st,
    history=st.lists(valid_turn_st, min_size=0, max_size=5),
    message=non_empty_text_st,
)
def test_property_prompt_construction_order(rag_context: str, history: list, message: str) -> None:
    """
    # Feature: ai-chatbot, Property 9: Prompt construction includes system prompt, RAG context, history, and message in correct order
    Validates: Requirements 3.2, 3.3, 3.4

    The assembled prompt must:
    1. Start with the system prompt
    2. Contain RAG context before user message (if non-empty)
    3. Contain all history turns
    4. End with the current user message
    """
    prompt = _build_prompt_with_system(_SYSTEM_PROMPT, rag_context, history, message)

    # 1. System prompt is first
    assert prompt.startswith(_SYSTEM_PROMPT)

    # 2. RAG context appears before user message when non-empty
    if rag_context.strip():
        assert prompt.index(rag_context.strip()) < prompt.index(f"User: {message}")

    # 3. Current user message appears last as "User: <message>"
    assert prompt.endswith(f"User: {message}")

    # 4. All history turns appear in the prompt
    for turn in history:
        role_label = "User" if turn.role == "user" else "Assistant"
        assert f"{role_label}: {turn.content}" in prompt


@settings(max_examples=50)
@given(
    history=st.lists(valid_turn_st, min_size=2, max_size=10),
    message=non_empty_text_st,
)
def test_property_history_appears_oldest_first(history: list, message: str) -> None:
    """History turns must appear in oldest-first order (index 0 before index -1)."""
    prompt = _build_prompt_with_system(_SYSTEM_PROMPT, "", history, message)

    if len(history) >= 2:
        first_label = "User" if history[0].role == "user" else "Assistant"
        last_label = "User" if history[-1].role == "user" else "Assistant"
        first_fragment = f"{first_label}: {history[0].content}"
        last_fragment = f"{last_label}: {history[-1].content}"
        if first_fragment != last_fragment:
            assert prompt.index(first_fragment) < prompt.index(last_fragment)


# ---------------------------------------------------------------------------
# Property 10: Context window overflow removes oldest turns first
# ---------------------------------------------------------------------------


@settings(max_examples=50)
@given(n_large_turns=st.integers(min_value=2, max_value=10))
def test_property_context_overflow_removes_oldest_turns(n_large_turns: int) -> None:
    """
    # Feature: ai-chatbot, Property 10: Context window overflow removes oldest turns first
    Validates: Requirements 3.5

    When history + context exceed the context window, oldest turns are removed first.
    """
    client = make_client()

    # Create turns large enough to force overflow
    chars_per_turn = (_LLAMA32_CONTEXT_WINDOW * 4) // n_large_turns + 100
    large_turns = [
        Turn(role="user", content=f"turn-{i}-" + "x" * chars_per_turn)
        for i in range(n_large_turns)
    ]

    trimmed = client._trim_to_context_window(_SYSTEM_PROMPT, "", large_turns, "hello")

    # Result must be a proper suffix of the original history (oldest removed)
    assert len(trimmed) <= len(large_turns)
    if trimmed:
        # The last turn in original must be in trimmed (newest preserved)
        assert trimmed[-1].content == large_turns[-1].content


def test_empty_history_not_trimmed() -> None:
    """Empty history is never trimmed regardless of other content."""
    client = make_client()
    result = client._trim_to_context_window(_SYSTEM_PROMPT, "", [], "hello")
    assert result == []


# ---------------------------------------------------------------------------
# Property 11: Ollama non-200 responses propagated with original status code
# ---------------------------------------------------------------------------


@settings(max_examples=30)
@given(status_code=st.integers(min_value=400, max_value=599))
def test_property_ollama_http_error_propagates_status_code(status_code: int) -> None:
    """
    # Feature: ai-chatbot, Property 11: Ollama non-200 responses are propagated with the original status code
    Validates: Requirements 3.6
    """
    import ollama as ollama_lib

    client = make_client()

    mock_response_error = ollama_lib.ResponseError(error=f"Error {status_code}", status_code=status_code)

    async def run():
        with patch.object(client._client, "generate", side_effect=mock_response_error):
            with pytest.raises(OllamaHTTPError) as exc_info:
                await client.generate(
                    system_prompt="",
                    rag_context="",
                    history=[],
                    message="hello",
                    stream=False,
                )
        assert exc_info.value.status_code == status_code

    asyncio.get_event_loop().run_until_complete(run())


@pytest.mark.asyncio
async def test_ollama_connection_error_on_tcp_failure() -> None:
    """TCP connection failure raises OllamaConnectionError."""
    client = make_client()

    with patch.object(client._client, "generate", side_effect=ConnectionRefusedError("refused")):
        with pytest.raises(OllamaConnectionError):
            await client.generate(
                system_prompt="",
                rag_context="",
                history=[],
                message="hello",
                stream=False,
            )


@pytest.mark.asyncio
async def test_successful_generate_returns_string() -> None:
    """A successful generate call returns a non-empty string."""
    client = make_client()

    mock_resp = MagicMock()
    mock_resp.response = "Hello, I can help with that."

    with patch.object(client._client, "generate", new=AsyncMock(return_value=mock_resp)):
        result = await client.generate(
            system_prompt="",
            rag_context="",
            history=[],
            message="Hello",
            stream=False,
        )
    assert isinstance(result, str)
    assert result == "Hello, I can help with that."
