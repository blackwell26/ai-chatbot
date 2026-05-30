"""
Initialise the Qdrant knowledge_base collection.

Connects to Qdrant using the QDRANT_URL environment variable
(default: http://localhost:6333) and creates the collection
specified by QDRANT_COLLECTION (default: knowledge_base) with
384-dimensional cosine-distance vectors if it does not already exist.

The script is idempotent — running it multiple times is safe.

Usage:
    python init_collection.py
"""

import os
import sys

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, VectorParams

# ---------------------------------------------------------------------------
# Configuration from environment variables
# ---------------------------------------------------------------------------
QDRANT_URL: str = os.environ.get("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME: str = os.environ.get("QDRANT_COLLECTION", "knowledge_base")

VECTOR_SIZE: int = 384
VECTOR_DISTANCE: Distance = Distance.COSINE


def collection_exists(client: QdrantClient, name: str) -> bool:
    """Return True if *name* is already present in Qdrant."""
    collections = client.get_collections().collections
    return any(c.name == name for c in collections)


def init_collection() -> None:
    """Connect to Qdrant and create the collection if it does not exist."""
    print(f"Connecting to Qdrant at {QDRANT_URL} …")

    try:
        client = QdrantClient(url=QDRANT_URL)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: Could not create Qdrant client: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        if collection_exists(client, COLLECTION_NAME):
            print(
                f"Collection '{COLLECTION_NAME}' already exists — nothing to do."
            )
            return

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=VECTOR_DISTANCE),
        )
        print(
            f"Collection '{COLLECTION_NAME}' created successfully "
            f"(size={VECTOR_SIZE}, distance={VECTOR_DISTANCE.value})."
        )

    except UnexpectedResponse as exc:
        print(
            f"ERROR: Qdrant returned an unexpected response: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(
            f"ERROR: Failed to initialise collection '{COLLECTION_NAME}': {exc}",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    init_collection()
