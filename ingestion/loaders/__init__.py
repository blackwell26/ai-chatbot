"""
Loaders package for the Ingestion Pipeline.

Provides file-format-specific loaders that each expose a ``load(file_path)``
function returning the raw text content of the file.

Modules:
    pdf_loader  — PDF files via pypdf
    text_loader — Plain-text (.txt) and Markdown (.md) files
"""

from .pdf_loader import load as load_pdf
from .text_loader import load as load_text

__all__ = ["load_pdf", "load_text"]
