"""Task 3: Retrieval pipeline, ek jagah. /chat aur eval.py dono YAHI function use karte hain,
isliye eval ke numbers wahi hain jo users ko milta hai.

    question
      -> [dense embedding]  +  [BM25 text]          (mode: dense | bm25 | hybrid)
      -> Milvus: workspace ke andar top-N candidates  (hybrid = RRF fusion)
      -> cross-encoder re-rank (agar on)               N=candidate_k (20) -> top_k (5)
      -> top_k Sources
"""
import time

from .config import get_settings
from .embeddings import get_embedder
from .metrics import RETRIEVAL_DURATION
from .reranker import get_reranker
from .schemas import Source
from .vectorstore import get_vectorstore


def retrieve(workspace_id: str, question: str, top_k: int | None = None) -> list[Source]:
    """Sync (CPU + blocking I/O). Async code se asyncio.to_thread(retrieve, ...) se bulao."""
    s = get_settings()
    k = top_k or s.top_k
    reranker = get_reranker()
    # Reranker on: zyada candidates lao (recall), reranker unme se best k chunega (precision)
    n = max(s.candidate_k, k) if reranker else k

    t0 = time.perf_counter()
    qvec = get_embedder().embed_query(question) if s.retrieval_mode != "bm25" else None
    sources = get_vectorstore().search(
        workspace_id=workspace_id, query_vector=qvec, query_text=question,
        top_k=n, mode=s.retrieval_mode, rrf_k=s.rrf_k, leg_k=s.candidate_k)
    RETRIEVAL_DURATION.labels("search").observe(time.perf_counter() - t0)

    if reranker:
        t1 = time.perf_counter()
        sources = reranker.rerank(question, sources)
        RETRIEVAL_DURATION.labels("rerank").observe(time.perf_counter() - t1)
    return sources[:k]
