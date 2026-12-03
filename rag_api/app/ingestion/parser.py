"""Step 1 — PARSE: PDF -> har page ka text.

Page number saath rakhte hain taaki answer mein citation de sakein ("page 4").
"""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Page:
    number: int   # 1-based
    text: str


def parse_pdf(path: Path) -> list[Page]:
    reader = PdfReader(str(path))
    pages: list[Page] = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # extra whitespace saaf karo — chunking aur embedding dono ke liye behtar
        text = " ".join(text.split())
        if text:
            pages.append(Page(number=i, text=text))
    return pages
