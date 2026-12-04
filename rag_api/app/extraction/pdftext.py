"""PDF -> text for extraction.

RAG ke liye `ingestion/parser.py` saari whitespace ek space bana deta hai (chunking ke liye theek).
Extraction mein LAYOUT matter karta hai: table ke columns, "label: value" ek line pe, totals right
side pe. pypdf `extraction_mode="layout"` columns ko spaces se jagah pe rakhta hai.
(eval: `--text-mode plain` se dono ka farak naap sakte ho.)
"""
import io
import re
from pathlib import Path

from pypdf import PdfReader


def pdf_text(src: Path | str | bytes, mode: str = "layout") -> str:
    reader = PdfReader(io.BytesIO(src) if isinstance(src, bytes) else str(src))
    pages = []
    for i, page in enumerate(reader.pages, 1):
        if mode == "layout":
            text = page.extract_text(extraction_mode="layout") or ""
            text = "\n".join(line.rstrip() for line in text.splitlines())
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
        else:
            text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append(f"--- page {i} ---\n{text}" if len(reader.pages) > 1 else text)
    return "\n\n".join(pages)
