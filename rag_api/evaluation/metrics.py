"""Retrieval metrics — pure functions, koi LLM nahi, free + deterministic.

"Relevant chunk" kaise pehchanein?
  Chunk IDs har re-ingest pe badal jaate hain (naya document_id), aur chunk_size badlo to
  chunk boundaries bhi. Isliye golden set mein chunk ID nahi, (filename + evidence text) hai:
  retrieved chunk relevant hai agar  filename match kare  AUR  uske text mein evidence ho.
  Isse chunk size/overlap badal ke bhi same golden set se compare kar sakte hain.

Hit rate@k: kitne % sawaalon mein top-k mein KAM SE KAM EK relevant chunk aaya.
            "Kya sahi info LLM tak pahunchi?"
MRR@k:      Mean Reciprocal Rank = average of 1/rank (pehla relevant chunk kis position pe).
            rank 1 -> 1.0, rank 2 -> 0.5, rank 5 -> 0.2, top-k mein nahi -> 0.
            "Sahi info kitni UPAR aayi?" — hit rate same ho tab bhi MRR ranking quality dikhata hai.
"""
import re
from collections.abc import Sequence


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_relevant(chunk_filename: str, chunk_text: str, filename: str, evidence: str) -> bool:
    return chunk_filename == filename and normalize(evidence) in normalize(chunk_text)


def first_relevant_rank(relevance: Sequence[bool]) -> int | None:
    """1-based rank of the first relevant result, or None."""
    for i, rel in enumerate(relevance, start=1):
        if rel:
            return i
    return None


def hit_at_k(relevance: Sequence[bool], k: int) -> float:
    return 1.0 if any(relevance[:k]) else 0.0


def reciprocal_rank(relevance: Sequence[bool], k: int) -> float:
    rank = first_relevant_rank(relevance[:k])
    return 1.0 / rank if rank else 0.0


def mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None
