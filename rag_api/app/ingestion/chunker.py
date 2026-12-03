"""Step 2 — CHUNK: lambe text ko chhote, overlapping tukdon mein todna.

Kyun?
  * Embedding model ki input limit hoti hai (bge-small ~512 tokens).
  * Chhota chunk = focused vector = better retrieval.
  * Overlap isliye ki koi sentence do chunks ki boundary pe kat jaaye to bhi
    poora meaning kam se kam ek chunk mein rahe.

Yeh tumhare streaming_generator.read_chunks jaisa hi hai, bas:
  * har page alag chunk hota hai (page number track karne ke liye)
  * cut ko sentence/word boundary pe shift karte hain (beech word mein nahi katna)
"""
from dataclasses import dataclass

from .parser import Page

# Preference order: paragraph > sentence > word boundary
_SEPARATORS = ["\n\n", ". ", "? ", "! ", "; ", ", ", " "]


@dataclass
class Chunk:
    text: str
    page: int
    chunk_index: int   # document ke andar global index


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap chunk_size se chhota hona chahiye")

    pieces: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # window ke second half mein best separator dhoondo
            window = text[start:end]
            for sep in _SEPARATORS:
                cut = window.rfind(sep, chunk_size // 2)
                if cut != -1:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)  # +1 guard: infinite loop kabhi nahi
    return pieces


def chunk_pages(pages: list[Page], chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for piece in _split_text(page.text, chunk_size, overlap):
            chunks.append(Chunk(text=piece, page=page.number, chunk_index=len(chunks)))
    return chunks
