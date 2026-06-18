#!/usr/bin/env python3
"""
Ingestion Pipeline CLI entry point.

Usage:
    python ingest.py --input-dir /documents [--chunk-size 512] [--overlap 50]
                     [--collection knowledge_base] [--qdrant-url http://localhost:6333]
                     [--ollama-url http://192.168.1.88:11434] [--category ""]

Requirements: 5.5, 5.6, 5.7, 5.8, 5.9, 5.10, 5.11
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from typing import List

import sys
import os
_INGESTION_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _INGESTION_DIR)

from chunker import Chunker
from embedder import Embedder
from loaders import pdf_loader, text_loader
from models import ChunkRecord
from store import VectorStore

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass
class FileResult:
    path: str
    status: str  # "success" | "skipped" | "error"
    chunk_count: int = 0
    reason: str = ""


def _load_file(file_path: str) -> str:
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    if ext == ".pdf":
        return pdf_loader.load(file_path)
    elif ext in (".txt", ".md"):
        return text_loader.load(file_path)
    raise ValueError(f"Unsupported extension: {ext}")


def run_ingestion(
    input_dir: str,
    chunk_size: int,
    overlap: int,
    collection: str,
    qdrant_url: str,
    ollama_url: str,
    category: str,
) -> List[FileResult]:
    """
    Walk *input_dir* recursively and ingest all supported files.

    Returns a list of FileResult describing outcome per file.
    """
    chunker = Chunker(chunk_size=chunk_size, overlap=overlap)
    embedder = Embedder(host=ollama_url)
    store = VectorStore(url=qdrant_url, collection=collection)

    results: List[FileResult] = []

    all_files = []
    for root, _, files in os.walk(input_dir):
        for fname in sorted(files):
            all_files.append(os.path.join(root, fname))

    halt = False
    for file_path in all_files:
        if halt:
            break

        _, ext = os.path.splitext(file_path)
        if ext.lower() not in _SUPPORTED_EXTENSIONS:
            logger.warning("Skipping unsupported file: %s", file_path)
            results.append(FileResult(path=file_path, status="skipped", reason="unsupported format"))
            continue

        try:
            # Idempotency: remove existing chunks before re-ingesting
            store.delete_by_source(file_path)

            text = _load_file(file_path)
            chunks = chunker.chunk(text)
            chunk_count = 0

            for idx, chunk_text in enumerate(chunks):
                embedding = embedder.embed(chunk_text)
                record = ChunkRecord(
                    source=file_path,
                    chunk_index=idx,
                    text=chunk_text,
                    embedding=embedding,
                    category=category,
                )
                store.upsert(record)
                chunk_count += 1

            results.append(FileResult(path=file_path, status="success", chunk_count=chunk_count))

        except Exception as exc:
            logger.error("Error processing %s: %s", file_path, exc)
            results.append(FileResult(path=file_path, status="error", reason=str(exc)))
            halt = True  # Halt remaining files on non-format error

    return results


def _print_summary(results: List[FileResult]) -> None:
    print("\n=== Ingestion Summary ===")
    for r in results:
        if r.status == "success":
            print(f"  [success] {r.path}  ({r.chunk_count} chunks)")
        elif r.status == "skipped":
            print(f"  [skipped] {r.path}  ({r.reason})")
        else:
            print(f"  [error]   {r.path}  ({r.reason})")
    print(f"\nTotal files: {len(results)}")
    counts = {"success": 0, "skipped": 0, "error": 0}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    print(f"  success: {counts['success']}  skipped: {counts['skipped']}  error: {counts['error']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the vector store")
    parser.add_argument("--input-dir", required=True, help="Directory containing documents")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--collection", default="knowledge_base")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--ollama-url", default="http://192.168.1.88:11434")
    parser.add_argument("--category", default="")
    args = parser.parse_args()

    results = run_ingestion(
        input_dir=args.input_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        ollama_url=args.ollama_url,
        category=args.category,
    )
    _print_summary(results)

    # Exit with non-zero if any file errored
    if any(r.status == "error" for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
