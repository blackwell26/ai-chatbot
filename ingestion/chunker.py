"""
Text chunking for the Ingestion Pipeline.

Wraps ``langchain_text_splitters.RecursiveCharacterTextSplitter`` with
validated configuration for chunk size and overlap.
"""

from __future__ import annotations

from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

_CHUNK_SIZE_MIN = 64
_CHUNK_SIZE_MAX = 2048
_OVERLAP_DEFAULT = 50


class Chunker:
    """Split raw text into overlapping chunks using RecursiveCharacterTextSplitter.

    Args:
        chunk_size: Maximum number of characters per chunk. Must be in the
                    range [64, 2048]. Defaults to 512.
        overlap:    Number of characters of overlap between consecutive chunks.
                    Must be in the range [0, chunk_size // 2] (i.e. 0–50% of
                    chunk_size). Defaults to 50.

    Raises:
        ValueError: If ``chunk_size`` is outside [64, 2048].
        ValueError: If ``overlap`` is outside [0, chunk_size // 2].
    """

    def __init__(self, chunk_size: int = 512, overlap: int = _OVERLAP_DEFAULT) -> None:
        if not (_CHUNK_SIZE_MIN <= chunk_size <= _CHUNK_SIZE_MAX):
            raise ValueError(
                f"chunk_size must be between {_CHUNK_SIZE_MIN} and {_CHUNK_SIZE_MAX}, "
                f"got {chunk_size}"
            )

        max_overlap = chunk_size // 2
        if not (0 <= overlap <= max_overlap):
            raise ValueError(
                f"overlap must be between 0 and {max_overlap} "
                f"(50% of chunk_size={chunk_size}), got {overlap}"
            )

        self._chunk_size = chunk_size
        self._overlap = overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk(self, text: str) -> List[str]:
        """Split *text* into a list of string chunks.

        Args:
            text: The raw document text to split.

        Returns:
            A list of non-empty string chunks.  Returns an empty list when
            *text* is empty or contains only whitespace.
        """
        if not text or not text.strip():
            return []

        return self._splitter.split_text(text)

    # ------------------------------------------------------------------
    # Properties (read-only)
    # ------------------------------------------------------------------

    @property
    def chunk_size(self) -> int:
        """Configured maximum chunk size in characters."""
        return self._chunk_size

    @property
    def overlap(self) -> int:
        """Configured overlap in characters."""
        return self._overlap
