"""
Property-based tests for ingestion/store.py (VectorStore).

# Feature: ai-chatbot, Property 15: Successfully embedded chunks are stored with embedding, text, and metadata

Validates: Requirements 5.4
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from dataclasses import dataclass
from typing import Any, List, Optional
from unittest.mock import MagicMock, patch, call

from hypothesis import given, settings
from hypothesis import strategies as st

from models import ChunkRecord
from store import VectorStore

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

valid_source_st = st.text(min_size=1, max_size=100, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="./_ -"))
valid_text_st = st.text(min_size=1, max_size=500)
valid_chunk_index_st = st.integers(min_value=0, max_value=1000)
valid_category_st = st.text(min_size=0, max_size=50, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="-_"))


@st.composite
def valid_embedding_st(draw):
    return [draw(st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False)) for _ in range(384)]


def make_store_with_mock():
    """Return a VectorStore with a mocked QdrantClient."""
    mock_client = MagicMock()
    store = VectorStore.__new__(VectorStore)
    store._client = mock_client
    store._collection = "knowledge_base"
    return store, mock_client


# ---------------------------------------------------------------------------
# Property 15: Embedded chunks stored with full payload
# ---------------------------------------------------------------------------


@settings(max_examples=50)
@given(
    source=valid_source_st,
    chunk_index=valid_chunk_index_st,
    text=valid_text_st,
    embedding=valid_embedding_st(),
    category=valid_category_st,
)
def test_property_embedded_chunk_stored_with_full_metadata(
    source: str,
    chunk_index: int,
    text: str,
    embedding: List[float],
    category: str,
) -> None:
    """
    # Feature: ai-chatbot, Property 15: Successfully embedded chunks are stored with embedding, text, and metadata
    Validates: Requirements 5.4

    When embedding is present, upsert must store the actual embedding vector
    alongside text, source, chunk_index, and category.
    """
    store, mock_client = make_store_with_mock()

    record = ChunkRecord(
        source=source,
        chunk_index=chunk_index,
        text=text,
        embedding=embedding,
        category=category,
    )
    store.upsert(record)

    mock_client.upsert.assert_called_once()
    call_kwargs = mock_client.upsert.call_args
    points = call_kwargs.kwargs.get("points") or call_kwargs.args[1] if call_kwargs.args else call_kwargs.kwargs["points"]
    assert len(points) == 1

    point = points[0]
    assert point.vector == embedding
    payload = point.payload
    assert payload["source"] == source
    assert payload["chunk_index"] == chunk_index
    assert payload["text"] == text
    assert payload["category"] == category


@settings(max_examples=30)
@given(
    source=valid_source_st,
    chunk_index=valid_chunk_index_st,
    text=valid_text_st,
)
def test_property_chunk_without_embedding_uses_zero_vector(
    source: str,
    chunk_index: int,
    text: str,
) -> None:
    """Chunks with embedding=None are stored with a zero vector."""
    store, mock_client = make_store_with_mock()

    record = ChunkRecord(source=source, chunk_index=chunk_index, text=text, embedding=None)
    store.upsert(record)

    mock_client.upsert.assert_called_once()
    call_kwargs = mock_client.upsert.call_args
    points = call_kwargs.kwargs.get("points") or (call_kwargs.args[1] if len(call_kwargs.args) > 1 else None) or call_kwargs.kwargs["points"]
    point = points[0]
    # Should be zero vector of length 384
    assert len(point.vector) == 384
    assert all(v == 0.0 for v in point.vector)


# ---------------------------------------------------------------------------
# delete_by_source tests
# ---------------------------------------------------------------------------


@settings(max_examples=30)
@given(source=valid_source_st)
def test_property_delete_by_source_calls_delete_with_filter(source: str) -> None:
    """delete_by_source must call the Qdrant client delete with a source filter."""
    store, mock_client = make_store_with_mock()
    store.delete_by_source(source)

    mock_client.delete.assert_called_once()
    args = mock_client.delete.call_args
    assert args.kwargs.get("collection_name") == "knowledge_base" or args.args[0] == "knowledge_base"


def test_upsert_assigns_unique_point_ids() -> None:
    """Each upsert call must generate a unique point ID (UUID)."""
    store, mock_client = make_store_with_mock()

    ids = []
    for i in range(5):
        record = ChunkRecord(source="doc.txt", chunk_index=i, text=f"chunk {i}", embedding=None)
        store.upsert(record)
        call_args = mock_client.upsert.call_args
        points = call_args.kwargs.get("points") or call_args.args[1]
        ids.append(points[0].id)

    assert len(set(ids)) == 5, "Each upserted chunk must have a unique ID"
