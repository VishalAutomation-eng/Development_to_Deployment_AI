"""Task 3: Cross-encoder re-ranker (top-20 -> top-5).

Bi-encoder (embeddings) vs cross-encoder:
  * Embedding model question aur chunk ko ALAG-ALAG vector banata hai, phir cosine. Fast (chunk
    vectors pehle se bane hain), lekin question aur chunk ke words kabhi "ek saath" nahi dekhe gaye.
  * Cross-encoder (question, chunk) PAIR ko ek saath padhta hai aur relevance score deta hai.
    Zyada accurate, lekin har pair ke liye model chalana padta hai: lakhon chunks par impossible.
Isliye two-stage: sasta retrieval (hybrid) top-20 candidates laata hai -> mehenga cross-encoder
sirf un 20 ko dobara rank karta hai -> top-5 LLM ko.

Model: ms-marco-MiniLM-L-6-v2 (80 MB, ONNX, CPU par ~20 pairs ~50-100 ms). Score = logit
(sirf ranking ke liye; probability nahi).
"""
from functools import lru_cache
from typing import Protocol

from .config import get_settings
from .schemas import Source


class Reranker(Protocol):
    model_name: str
    def rerank(self, query: str, sources: list[Source]) -> list[Source]: ...


class FastEmbedReranker:
    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # lazy: model load slow hai
        self.model = TextCrossEncoder(model_name=model_name)
        self.model_name = model_name

    def rerank(self, query: str, sources: list[Source]) -> list[Source]:
        if not sources:
            return []
        scores = list(self.model.rerank(query, [s.text for s in sources], batch_size=32))
        ranked = sorted(zip(scores, sources), key=lambda p: p[0], reverse=True)
        return [s.model_copy(update={"score": round(float(sc), 4)}) for sc, s in ranked]


@lru_cache
def get_reranker() -> Reranker | None:
    s = get_settings()
    if s.reranker == "none":
        return None
    if s.reranker == "fastembed":
        return FastEmbedReranker(s.reranker_model)
    raise ValueError(f"unknown reranker: {s.reranker!r} (use 'fastembed' or 'none')")
