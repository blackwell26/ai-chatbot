"""
Property-based tests for RAGService.

# Feature: ai-chatbot, Property 12: RAG retrieval always embeds before querying Vector_DB
# Feature: ai-chatbot, Property 13: Retrieved chunks formatted as numbered context block with source citations
# Feature: ai-chatbot, Property 19: Vector_DB filtered queries return only matching chunks

Validates: Requirements 4.1, 4.4, 4.6, 6.5
"""

from __future__ import annotations

import asyncio
import pytest
from dataclasses import dataclass, field
from typing import Any, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch, call

from hypothesis import given, settings
from hypothesis import strategies as st

from app.services.rag_service import RAGService
from app.services.embedding_service import EmbeddingService, EmbeddingError

# ---------------------------------------------------------------------------
# Helpers / mock builders
# ---------------------------------------------------------------------------

@dataclass
class MockScoredPoint:
    payload: dict
    score: float = 0.9
    id: int = 1


def make_mock_hit(source: str, chunk_index: int, text: str) -> MockScoredPoint:
    return MockScoredPoint(
        payload={"source": source, "chunk_index": chunk_index, "text": text},
        score=0.9,
    )


def make_rag_service(
    embed_result=None,
    embed_raises=False,
    search_results=None,
    search_raises=False,
) -> RAGService:
    mock_embed = AsyncMock(spec=EmbeddingService)
    if embed_raises:
        mock_embed.embed.side_effect = EmbeddingError("embed failed")
    else:
        mock_embed.embed.return_value = embed_result or [0.1] * 384

    mock_qdrant = AsyncMock()
    if search_raises:
        mock_qdrant.search.side_effect = Exception("qdrant unreachable")
    else:
        mock_qdrant.search.return_value = search_results or []

    with patch("app.services.rag_service.settings") as mock_settings:
        mock_settings.qdrant_collection = "knowledge_base"
        mock_settings.rag_top_k = 5
        mock_settings.rag_similarity_threshold = 0.5
        svc = RAGService.__new__(RAGService)
        svc._embed = mock_embed
        svc._qdrant = mock_qdrant
        svc._collection = "knowledge_base"
        svc._top_k = 5
        svc._threshold = 0.5

    return svc, mock_embed, mock_qdrant


# ---------------------------------------------------------------------------
# Property 12: Embedding called before Qdrant query
# ---------------------------------------------------------------------------


@settings(max_examples=50)
@given(message=st.text(min_size=1, max_size=200))
def test_property_embed_called_before_qdrant_query(message: str) -> None:
    """
    # Feature: ai-chatbot, Property 12: RAG retrieval always embeds the message before querying the Vector_DB
    Validates: Requirements 4.1
    """
    svc, mock_embed, mock_qdrant = make_rag_service()

    call_order = []
    mock_embed.embed.side_effect = lambda *a, **kw: call_order.append("embed") or asyncio.coroutine(lambda: [0.1]*384)()

    async def embed_tracked(text):
        call_order.append("embed")
        return [0.1] * 384

    async def search_tracked(*a, **kw):
        call_order.append("search")
        return []

    svc._embed.embed = embed_tracked
    svc._qdrant.search = search_tracked

    asyncio.get_event_loop().run_until_complete(svc.retrieve(message))

    assert "embed" in call_order
    assert "search" in call_order
    assert call_order.index("embed") < call_order.index("search"), \
        "embed must be called before qdrant search"


def test_embedding_failure_sets_retrieval_skipped() -> None:
    """When embedding fails, retrieval_skipped=True is returned."""
    svc, _, _ = make_rag_service(embed_raises=True)

    ctx, retrieval_used, retrieval_skipped, no_context = asyncio.get_event_loop().run_until_complete(
        svc.retrieve("hello")
    )
    assert retrieval_skipped is True
    assert retrieval_used is False
    assert ctx == ""


# ---------------------------------------------------------------------------
# Property 13: Context block formatted with numbered source citations
# ---------------------------------------------------------------------------


@settings(max_examples=50)
@given(
    hits_data=st.lists(
        st.tuples(
            st.text(min_size=1, max_size=50, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="./_ -")),
            st.integers(min_value=0, max_value=100),
            st.text(min_size=1, max_size=200),
        ),
        min_size=1,
        max_size=5,
    )
)
def test_property_context_block_format(hits_data) -> None:
    """
    # Feature: ai-chatbot, Property 13: Retrieved chunks are formatted as a numbered context block with source citations
    Validates: Requirements 4.4, 4.6
    """
    hits = [make_mock_hit(source, idx, text) for source, idx, text in hits_data]
    svc, _, _ = make_rag_service(search_results=hits)

    ctx, retrieval_used, retrieval_skipped, no_context = asyncio.get_event_loop().run_until_complete(
        svc.retrieve("question")
    )

    assert retrieval_used is True
    assert ctx.startswith("[Context]")

    for i, (source, chunk_index, text) in enumerate(hits_data, start=1):
        expected_citation = f"[Source: {source}, Chunk {chunk_index}]"
        assert str(i) + "." in ctx
        assert expected_citation in ctx
        assert text in ctx


def test_no_results_sets_no_context_found() -> None:
    """Empty Qdrant results set no_context_found=True."""
    svc, _, _ = make_rag_service(search_results=[])

    ctx, retrieval_used, retrieval_skipped, no_context = asyncio.get_event_loop().run_until_complete(
        svc.retrieve("question")
    )
    assert no_context is True
    assert retrieval_used is False
    assert ctx == ""


# ---------------------------------------------------------------------------
# Property 19: Filtered queries return only matching chunks
# ---------------------------------------------------------------------------


@settings(max_examples=30)
@given(
    category=st.text(min_size=1, max_size=30, alphabet=st.characters(whitelist_categories=("Lu", "Ll"), whitelist_characters="-_")),
    hits_data=st.lists(
        st.tuples(
            st.text(min_size=1, max_size=30),
            st.integers(min_value=0, max_value=50),
            st.text(min_size=1, max_size=100),
        ),
        min_size=1,
        max_size=3,
    ),
)
def test_property_category_filter_applied(category: str, hits_data) -> None:
    """
    # Feature: ai-chatbot, Property 19: Vector_DB filtered queries return only matching chunks
    Validates: Requirements 6.5

    When category filter is provided, the Qdrant search must be called with
    a filter argument.
    """
    hits = [make_mock_hit(s, i, t) for s, i, t in hits_data]
    svc, _, mock_qdrant = make_rag_service(search_results=hits)

    asyncio.get_event_loop().run_until_complete(svc.retrieve("question", category=category))

    # Verify Qdrant was called with a filter
    call_kwargs = mock_qdrant.search.call_args.kwargs
    assert call_kwargs.get("query_filter") is not None, \
        "Qdrant search must include a filter when category is specified"
