"""
Embedding service for the AI Chatbot API Gateway.

Calls Ollama's embed API to produce 384-dimensional float vectors.
"""

from __future__ import annotations

import logging
from typing import List

import ollama

from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when the embedding call fails for any reason."""


class EmbeddingService:
    """Async service that calls Ollama to produce text embeddings."""

    def __init__(self) -> None:
        base_url = f"http://{settings.ollama_host}:{settings.ollama_port}"
        self._client = ollama.AsyncClient(host=base_url)
        self._model = settings.ollama_embed_model

    async def embed(self, text: str) -> List[float]:
        """
        Embed *text* using the configured Ollama embedding model.

        Args:
            text: The text to embed.

        Returns:
            A list of floats representing the embedding vector.

        Raises:
            EmbeddingError: On any failure (connection, HTTP error, etc.).
        """
        try:
            response = await self._client.embed(model=self._model, input=text)
            # response.embeddings is List[List[float]]; take the first vector
            return response.embeddings[0]
        except Exception as exc:
            logger.warning("Embedding failed for text of length %d: %s", len(text), exc)
            raise EmbeddingError(f"Embedding failed: {exc}") from exc
