"""
Plain-text and Markdown loader for the Ingestion Pipeline.

Reads .txt and .md files as UTF-8 encoded plain text.
"""

from __future__ import annotations

import os

_SUPPORTED_EXTENSIONS = {".txt", ".md"}


def load(file_path: str) -> str:
    """Read and return the full text content of a .txt or .md file.

    Args:
        file_path: Absolute or relative path to the text or Markdown file.

    Returns:
        The complete file contents as a UTF-8 decoded string.

    Raises:
        FileNotFoundError: If the file does not exist at *file_path*.
        ValueError: If the file extension is not .txt or .md.
        UnicodeDecodeError: If the file cannot be decoded as UTF-8.
        OSError: If the file cannot be opened due to a permission or I/O error.
    """
    _, ext = os.path.splitext(file_path)
    if ext.lower() not in _SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            f"load only accepts {sorted(_SUPPORTED_EXTENSIONS)}."
        )

    with open(file_path, "r", encoding="utf-8") as fh:
        return fh.read()
