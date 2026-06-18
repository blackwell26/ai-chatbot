"""
RAG pipeline service for the AI Chatbot API Gateway.

Orchestrates: embed message → query Qdrant → format context block.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from app.config import settings
from app.services.embedding_service import EmbeddingService, EmbeddingError

logger = logging.getLogger(__name__)


class RAGService:
    """
    Retrieval-Augmented Generation pipeline.

    retrieve() returns:
        (context_str, retrieval_used, retrieval_skipped, no_context_found)
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        qdrant_client: AsyncQdrantClient,
    ) -> None:
        self._embed = embedding_service
        self._qdrant = qdrant_client
        self._collection = settings.qdrant_collection
        self._top_k = settings.rag_top_k
        self._threshold = settings.rag_similarity_threshold

    async def retrieve(
        self,
        message: str,
        category: Optional[str] = None,
    ) -> Tuple[str, bool, bool, bool]:
        """
        Retrieve relevant context for *message*.

        Returns
        -------
        context_str     : Formatted numbered context block (empty string if none).
        retrieval_used  : True when chunks above threshold were found.
        retrieval_skipped: True when embedding failed.
        no_context_found : True when query returned no results above threshold.
        """
        # Step 1: Embed the message
        try:
            vector = await self._embed.embed(message)
        except EmbeddingError:
            logger.warning("Embedding failed; skipping retrieval")
            return "", False, True, False

        # Step 2: Query Qdrant
        query_filter = None
        if category:
            query_filter = Filter(
                must=[FieldCondition(key="category", match=MatchValue(value=category))]
            )

        try:
            results = await self._qdrant.search(
                collection_name=self._collection,
                query_vector=vector,
                limit=self._top_k,
                score_threshold=self._threshold,
                query_filter=query_filter,
                with_payload=True,
            )
        except Exception as exc:
            logger.error("Qdrant query failed: %s", exc)
            raise

        if not results:
            return "", False, False, True

        # Step 3: Format context block
        lines: List[str] = ["[Context]"]
        for i, hit in enumerate(results, start=1):
            payload = hit.payload or {}
            source = payload.get("source", "unknown")
            chunk_index = payload.get("chunk_index", 0)
            text = payload.get("text", "")
            lines.append(f"{i}. [Source: {source}, Chunk {chunk_index}] {text}")

        context_str = "\n".join(lines)
        return context_str, True, False, False
