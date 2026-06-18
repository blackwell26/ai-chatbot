"""
Qdrant vector store for the Ingestion Pipeline.

Provides delete_by_source() for idempotent re-ingestion and upsert() to store chunks.
"""

from __future__ import annotations

import uuid
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
    PointStruct,
    VectorParams,
    Distance,
)

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import ChunkRecord

_DEFAULT_QDRANT_URL = "http://localhost:6333"
_VECTOR_SIZE = 384
_ZERO_VECTOR = [0.0] * _VECTOR_SIZE


class VectorStore:
    """Wraps Qdrant client for ingestion operations."""

    def __init__(
        self,
        url: str = _DEFAULT_QDRANT_URL,
        collection: str = "knowledge_base",
    ) -> None:
        self._client = QdrantClient(url=url)
        self._collection = collection

    def delete_by_source(self, source: str) -> None:
        """
        Delete all points whose payload.source equals *source*.

        Used before re-ingesting a file to prevent duplicate chunks.
        """
        self._client.delete(
            collection_name=self._collection,
            points_selector=Filter(
                must=[FieldCondition(key="source", match=MatchValue(value=source))]
            ),
        )

    def upsert(self, chunk_record: ChunkRecord) -> None:
        """
        Upsert a single chunk into the Qdrant collection.

        When embedding is None, a zero vector is stored so the point can
        still be retrieved by metadata filtering.
        """
        vector = chunk_record.embedding if chunk_record.embedding is not None else _ZERO_VECTOR

        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "source": chunk_record.source,
                "chunk_index": chunk_record.chunk_index,
                "text": chunk_record.text,
                "category": chunk_record.category,
            },
        )
        self._client.upsert(collection_name=self._collection, points=[point])
