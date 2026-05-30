"""
Data models for the Ingestion Pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ChunkRecord:
    """Represents a single text chunk produced by the ingestion pipeline.

    Attributes:
        source:      Relative file path from the input directory.
        chunk_index: Zero-based index of this chunk within the source document.
        text:        Raw chunk text.
        embedding:   384-dimensional float vector, or None if embedding failed.
        category:    Optional document category tag (e.g. "faq", "returns-policy").
    """

    source: str
    chunk_index: int
    text: str
    embedding: Optional[List[float]]
    category: str = ""
