"""Step 3 — EMBED: text -> vector (list of floats).

Similar meaning wale texts ke vectors paas-paas hote hain (cosine similarity).
Chunks aur user question dono ko SAME model se embed karna zaroori hai.

Providers:
  * ServiceEmbedder   — aapki GPU Embedding Service: POST {url}/embed {"texts": [...]}
  * FastEmbedEmbedder — local model (BAAI/bge-small-en-v1.5, 384-dim), CPU pe ONNX.
  * HashEmbedder      — fake, deterministic; tests/offline ke liye (semantic nahi hai!).
"""
import hashlib
import math
import re
from functools import lru_cache
from typing import Protocol

from .config import get_settings


class Embedder(Protocol):
    dim: int
    model_name: str
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class ServiceEmbedder:
    """Remote embedding service. Sync httpx — callers isse asyncio.to_thread mein chalate hain."""

    def __init__(self, base_url: str, dim: int, batch_size: int = 64):
        import httpx
        self.url = base_url.rstrip("/") + "/embed"
        self.http = httpx.Client(timeout=120)
        self.dim = dim
        self.batch_size = batch_size
        # Service kaunsa model chala rahi hai — index ke saath record karte hain (vectorstore.py)
        probe = self._call(["probe"])
        self.model_name = self._last_model
        if len(probe[0]) != dim:
            raise RuntimeError(f"Embedding service returned dim {len(probe[0])}, expected {dim} "
                               f"(set RAG_EMBEDDING_DIM)")

    def _call(self, texts: list[str]) -> list[list[float]]:
        r = self.http.post(self.url, json={"texts": texts, "normalize": True})
        r.raise_for_status()
        body = r.json()
        self._last_model = body.get("model", "unknown")
        return body["embeddings"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._call(texts[i:i + self.batch_size]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._call([text])[0]


class FastEmbedEmbedder:
    def __init__(self, model_name: str, dim: int):
        from fastembed import TextEmbedding  # lazy import: model load slow hai
        self.model = TextEmbedding(model_name=model_name)
        self.model_name = model_name
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        # bge models query ke liye alag prefix use karte hain; fastembed handle karta hai
        return next(iter(self.model.query_embed(text))).tolist()


class HashEmbedder:
    """Bag-of-words hashing trick. Same words -> similar vector. Sirf testing."""

    def __init__(self, dim: int):
        self.dim = dim
        self.model_name = "hash"

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@lru_cache
def get_embedder() -> Embedder:
    s = get_settings()
    if s.embedding_provider == "hash":
        return HashEmbedder(s.embedding_dim)
    if s.embedding_provider == "service":
        if not s.embedding_service_url:
            raise RuntimeError("RAG_EMBEDDING_PROVIDER=service but EMBEDDING_SERVICE_URL is not set")
        return ServiceEmbedder(s.embedding_service_url, s.embedding_dim)
    return FastEmbedEmbedder(s.embedding_model, s.embedding_dim)
