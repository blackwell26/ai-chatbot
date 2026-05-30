"""
PDF loader for the Ingestion Pipeline.

Uses pypdf to extract text from all pages of a PDF file.
"""

from __future__ import annotations

import pypdf


def load(file_path: str) -> str:
    """Extract and return the full text content of a PDF file.

    Reads every page of the PDF and concatenates the extracted text with
    newline separators.

    Args:
        file_path: Absolute or relative path to the PDF file.

    Returns:
        A single string containing the concatenated text of all pages.

    Raises:
        FileNotFoundError: If the file does not exist at *file_path*.
        pypdf.errors.PdfReadError: If the file cannot be parsed as a valid PDF.
        OSError: If the file cannot be opened due to a permission or I/O error.
    """
    reader = pypdf.PdfReader(file_path)

    pages: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)

    return "\n".join(pages)
