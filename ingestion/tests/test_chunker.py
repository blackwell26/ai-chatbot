"""
Unit and property-based tests for ingestion/chunker.py.

Property-based tests use Hypothesis.

# Feature: ai-chatbot, Property 14: Chunk size constraint is respected for all produced chunks
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import sys
import os

# Allow importing from the ingestion package root when running tests from
# within the ingestion/ directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunker import Chunker

# ---------------------------------------------------------------------------
# Unit tests — construction / validation
# ---------------------------------------------------------------------------


class TestChunkerInit:
    def test_default_parameters(self):
        c = Chunker()
        assert c.chunk_size == 512
        assert c.overlap == 50

    def test_custom_valid_parameters(self):
        c = Chunker(chunk_size=256, overlap=64)
        assert c.chunk_size == 256
        assert c.overlap == 64

    def test_minimum_chunk_size(self):
        c = Chunker(chunk_size=64, overlap=0)
        assert c.chunk_size == 64

    def test_maximum_chunk_size(self):
        c = Chunker(chunk_size=2048, overlap=1024)
        assert c.chunk_size == 2048

    def test_zero_overlap(self):
        c = Chunker(chunk_size=512, overlap=0)
        assert c.overlap == 0

    def test_max_overlap_exactly_half(self):
        # overlap == chunk_size // 2 is the boundary — must be accepted
        c = Chunker(chunk_size=512, overlap=256)
        assert c.overlap == 256

    # --- invalid chunk_size ---

    def test_chunk_size_below_minimum_raises(self):
        with pytest.raises(ValueError, match="chunk_size"):
            Chunker(chunk_size=63)

    def test_chunk_size_above_maximum_raises(self):
        with pytest.raises(ValueError, match="chunk_size"):
            Chunker(chunk_size=2049)

    def test_chunk_size_zero_raises(self):
        with pytest.raises(ValueError, match="chunk_size"):
            Chunker(chunk_size=0)

    def test_chunk_size_negative_raises(self):
        with pytest.raises(ValueError, match="chunk_size"):
            Chunker(chunk_size=-1)

    # --- invalid overlap ---

    def test_overlap_exceeds_half_chunk_size_raises(self):
        with pytest.raises(ValueError, match="overlap"):
            Chunker(chunk_size=512, overlap=257)

    def test_overlap_negative_raises(self):
        with pytest.raises(ValueError, match="overlap"):
            Chunker(chunk_size=512, overlap=-1)


# ---------------------------------------------------------------------------
# Unit tests — chunk() method
# ---------------------------------------------------------------------------


class TestChunkerChunk:
    def test_empty_string_returns_empty_list(self):
        c = Chunker()
        assert c.chunk("") == []

    def test_whitespace_only_returns_empty_list(self):
        c = Chunker()
        assert c.chunk("   \n\t  ") == []

    def test_short_text_returns_single_chunk(self):
        c = Chunker(chunk_size=512, overlap=0)
        text = "Hello, world!"
        result = c.chunk(text)
        assert len(result) == 1
        assert result[0] == text

    def test_long_text_produces_multiple_chunks(self):
        c = Chunker(chunk_size=100, overlap=0)
        # 500 characters of text should produce at least 4 chunks
        text = "A" * 500
        result = c.chunk(text)
        assert len(result) > 1

    def test_all_chunks_are_strings(self):
        c = Chunker(chunk_size=200, overlap=20)
        text = "word " * 200  # ~1000 chars
        result = c.chunk(text)
        assert all(isinstance(chunk, str) for chunk in result)

    def test_all_chunks_non_empty(self):
        c = Chunker(chunk_size=200, overlap=20)
        text = "word " * 200
        result = c.chunk(text)
        assert all(len(chunk) > 0 for chunk in result)

    def test_no_chunk_exceeds_chunk_size(self):
        chunk_size = 128
        c = Chunker(chunk_size=chunk_size, overlap=0)
        text = "The quick brown fox jumps over the lazy dog. " * 50
        result = c.chunk(text)
        for chunk in result:
            assert len(chunk) <= chunk_size, (
                f"Chunk of length {len(chunk)} exceeds chunk_size={chunk_size}"
            )

    def test_returns_list_type(self):
        c = Chunker()
        result = c.chunk("some text")
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------

# Valid chunk_size and overlap strategies
valid_chunk_size = st.integers(min_value=64, max_value=2048)


@st.composite
def valid_chunker_params(draw):
    chunk_size = draw(valid_chunk_size)
    overlap = draw(st.integers(min_value=0, max_value=chunk_size // 2))
    return chunk_size, overlap


@given(params=valid_chunker_params(), text=st.text(min_size=1, max_size=5000))
@settings(max_examples=100)
def test_property_chunk_size_constraint(params, text):
    """
    **Validates: Requirements 5.2**

    Property 14: For any input document and valid chunk size configuration
    (64–2048), all chunks produced by the Ingestion_Pipeline shall have a
    character count less than or equal to the configured chunk size.
    """
    chunk_size, overlap = params
    chunker = Chunker(chunk_size=chunk_size, overlap=overlap)
    chunks = chunker.chunk(text)
    for chunk in chunks:
        assert len(chunk) <= chunk_size, (
            f"Chunk length {len(chunk)} exceeds chunk_size={chunk_size}"
        )


@given(
    chunk_size=st.integers(min_value=64, max_value=2048),
    overlap=st.integers(min_value=0, max_value=2048),
)
@settings(max_examples=100)
def test_property_invalid_overlap_raises(chunk_size, overlap):
    """
    For any overlap that exceeds 50% of chunk_size, Chunker.__init__ must
    raise ValueError.
    """
    max_valid_overlap = chunk_size // 2
    if overlap > max_valid_overlap:
        with pytest.raises(ValueError, match="overlap"):
            Chunker(chunk_size=chunk_size, overlap=overlap)
    else:
        # Should not raise
        Chunker(chunk_size=chunk_size, overlap=overlap)


@given(
    chunk_size=st.integers(min_value=-(2 ** 31), max_value=2 ** 31 - 1).filter(
        lambda x: x < 64 or x > 2048
    )
)
@settings(max_examples=100)
def test_property_invalid_chunk_size_raises(chunk_size):
    """
    For any chunk_size outside [64, 2048], Chunker.__init__ must raise ValueError.
    """
    with pytest.raises(ValueError, match="chunk_size"):
        Chunker(chunk_size=chunk_size)


@given(params=valid_chunker_params(), text=st.text(min_size=0, max_size=3000))
@settings(max_examples=100)
def test_property_chunks_are_non_empty_strings(params, text):
    """
    For any valid configuration and any input text, every element in the
    returned list must be a non-empty string.
    """
    chunk_size, overlap = params
    chunker = Chunker(chunk_size=chunk_size, overlap=overlap)
    chunks = chunker.chunk(text)
    assert isinstance(chunks, list)
    for chunk in chunks:
        assert isinstance(chunk, str)
        assert len(chunk) > 0
