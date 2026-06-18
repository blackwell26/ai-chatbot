"""
Embedder for the Ingestion Pipeline.

Calls Ollama's embed API; returns None on failure (chunk stored without vector).
"""

from __future__ import annotations

import logging
from typing import List, Optional

import ollama

logger = logging.getLogger(__name__)

_DEFAULT_HOST = "http://192.168.1.88:11434"
_DEFAULT_MODEL = "all-minilm:l6-v2"


class Embedder:
    """Synchronous wrapper around Ollama's embed API for ingestion use."""

    def __init__(
        self,
        host: str = _DEFAULT_HOST,
        model: str = _DEFAULT_MODEL,
    ) -> None:
        self._client = ollama.Client(host=host)
        self._model = model

    def embed(self, text: str) -> Optional[List[float]]:
        """
        Produce a 384-dim embedding for *text*.

        Returns None and logs a warning on any failure so the caller can
        store the chunk without an embedding rather than aborting.
        """
        try:
            response = self._client.embed(model=self._model, input=text)
            return response.embeddings[0]
        except Exception as exc:
            logger.warning("Embedding failed for text of length %d: %s", len(text), exc)
            return None
