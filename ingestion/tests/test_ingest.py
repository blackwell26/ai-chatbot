"""
Property-based tests for ingestion/ingest.py.

# Feature: ai-chatbot, Property 16: Re-ingesting a document does not create duplicate chunks
# Feature: ai-chatbot, Property 17: Ingestion summary report lists every processed file with its status
# Feature: ai-chatbot, Property 18: Unsupported files are skipped without halting processing of supported files

Validates: Requirements 5.5, 5.6, 5.8, 5.10
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from typing import List
from unittest.mock import MagicMock, patch, call

from hypothesis import given, settings
from hypothesis import strategies as st

from ingest import run_ingestion, FileResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

valid_text_st = st.text(
    min_size=10,
    max_size=200,
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd", "Zs"), whitelist_characters=" .,!?"),
)


def make_txt_file(tmpdir: str, name: str, content: str) -> str:
    path = os.path.join(tmpdir, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def mock_store_factory():
    """Return a VectorStore mock that tracks upsert and delete calls."""
    store = MagicMock()
    store.upsert = MagicMock()
    store.delete_by_source = MagicMock()
    return store


def mock_embedder_factory(return_none: bool = False):
    embedder = MagicMock()
    embedder.embed = MagicMock(return_value=None if return_none else [0.1] * 384)
    return embedder


# ---------------------------------------------------------------------------
# Property 16: Re-ingestion does not create duplicate chunks
# ---------------------------------------------------------------------------


@settings(max_examples=30)
@given(content=valid_text_st)
def test_property_re_ingestion_deletes_before_inserting(content: str) -> None:
    """
    # Feature: ai-chatbot, Property 16: Re-ingesting a document does not create duplicate chunks
    Validates: Requirements 5.5

    Before processing each file, delete_by_source must be called to remove
    existing chunks, ensuring idempotency.
    """
    mock_store = mock_store_factory()
    mock_embedder = mock_embedder_factory()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = make_txt_file(tmpdir, "doc.txt", content)

        with patch("ingest.VectorStore", return_value=mock_store), \
             patch("ingest.Embedder", return_value=mock_embedder):
            results = run_ingestion(
                input_dir=tmpdir,
                chunk_size=512,
                overlap=50,
                collection="kb",
                qdrant_url="http://localhost:6333",
                ollama_url="http://localhost:11434",
                category="",
            )

    # delete_by_source must be called exactly once for the file
    mock_store.delete_by_source.assert_called_once_with(path)


@settings(max_examples=20)
@given(content=valid_text_st)
def test_property_re_ingestion_delete_called_before_upsert(content: str) -> None:
    """delete_by_source is called before any upsert for a given source."""
    call_order = []
    mock_store = MagicMock()
    mock_store.delete_by_source.side_effect = lambda *a, **kw: call_order.append("delete")
    mock_store.upsert.side_effect = lambda *a, **kw: call_order.append("upsert")
    mock_embedder = mock_embedder_factory()

    with tempfile.TemporaryDirectory() as tmpdir:
        make_txt_file(tmpdir, "doc.txt", content)

        with patch("ingest.VectorStore", return_value=mock_store), \
             patch("ingest.Embedder", return_value=mock_embedder):
            run_ingestion(
                input_dir=tmpdir, chunk_size=512, overlap=50, collection="kb",
                qdrant_url="http://localhost:6333", ollama_url="http://localhost:11434", category="",
            )

    if call_order:
        assert call_order[0] == "delete", "delete_by_source must be called before any upsert"


# ---------------------------------------------------------------------------
# Property 17: Summary report lists every processed file
# ---------------------------------------------------------------------------


@settings(max_examples=20)
@given(
    n_txt=st.integers(min_value=1, max_value=4),
    n_unsupported=st.integers(min_value=0, max_value=3),
)
def test_property_summary_lists_every_file(n_txt: int, n_unsupported: int) -> None:
    """
    # Feature: ai-chatbot, Property 17: Ingestion summary report lists every processed file with its status
    Validates: Requirements 5.6, 5.10

    The returned results list must contain one entry per file in the input dir.
    """
    mock_store = mock_store_factory()
    mock_embedder = mock_embedder_factory()

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(n_txt):
            make_txt_file(tmpdir, f"doc_{i}.txt", f"content {i} " * 20)
        for i in range(n_unsupported):
            make_txt_file(tmpdir, f"unsupported_{i}.xyz", "ignored")

        with patch("ingest.VectorStore", return_value=mock_store), \
             patch("ingest.Embedder", return_value=mock_embedder):
            results = run_ingestion(
                input_dir=tmpdir, chunk_size=512, overlap=50, collection="kb",
                qdrant_url="http://localhost:6333", ollama_url="http://localhost:11434", category="",
            )

    total = n_txt + n_unsupported
    assert len(results) == total, f"Expected {total} results, got {len(results)}"

    statuses = {r.status for r in results}
    assert statuses.issubset({"success", "skipped", "error"})

    success_count = sum(1 for r in results if r.status == "success")
    skipped_count = sum(1 for r in results if r.status == "skipped")
    assert success_count == n_txt
    assert skipped_count == n_unsupported


# ---------------------------------------------------------------------------
# Property 18: Unsupported files skipped without halting supported files
# ---------------------------------------------------------------------------


@settings(max_examples=20)
@given(
    n_supported=st.integers(min_value=1, max_value=4),
    n_unsupported=st.integers(min_value=1, max_value=3),
)
def test_property_unsupported_files_skipped_not_halting(n_supported: int, n_unsupported: int) -> None:
    """
    # Feature: ai-chatbot, Property 18: Unsupported files are skipped without halting processing of supported files
    Validates: Requirements 5.8
    """
    mock_store = mock_store_factory()
    mock_embedder = mock_embedder_factory()

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(n_supported):
            make_txt_file(tmpdir, f"doc_{i}.txt", f"content {i} " * 20)
        for i in range(n_unsupported):
            make_txt_file(tmpdir, f"bad_{i}.xyz", "ignored")

        with patch("ingest.VectorStore", return_value=mock_store), \
             patch("ingest.Embedder", return_value=mock_embedder):
            results = run_ingestion(
                input_dir=tmpdir, chunk_size=512, overlap=50, collection="kb",
                qdrant_url="http://localhost:6333", ollama_url="http://localhost:11434", category="",
            )

    txt_results = [r for r in results if r.path.endswith(".txt")]
    xyz_results = [r for r in results if r.path.endswith(".xyz")]

    # All supported files should be processed (success or error, not skipped)
    for r in txt_results:
        assert r.status in ("success", "error"), f"{r.path} should not be skipped"

    # All unsupported files should be skipped
    for r in xyz_results:
        assert r.status == "skipped", f"{r.path} should be skipped"
