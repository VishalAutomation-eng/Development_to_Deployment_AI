"""Task 3: hybrid search, BM25 normalization, re-ranker pipeline (offline, hash embedder)."""
import uuid

import pytest

from app.text import bm25_text


def test_bm25_text_stems_and_drops_stopwords():
    assert bm25_text("The employees' leaves and policies") == "employe leav polici"
    assert bm25_text("The employees' leaves", stem=False) == "employees leaves"
    assert bm25_text("Port 19530 and gRPC") == "port 19530 grpc"


@pytest.fixture
def store(tmp_path):
    from app.embeddings import HashEmbedder
    from app.ingestion.chunker import Chunk
    from app.vectorstore import VectorStore

    emb = HashEmbedder(64)
    vs = VectorStore(str(tmp_path / "r.db"), "r", 64, embedder_id="hash:hash")
    texts = {
        "leave.pdf": "Employees receive 24 days of annual leave each year.",
        "milvus.pdf": "Milvus listens on port 19530 for gRPC clients.",
        "docker.pdf": "Docker packages an application into an image.",
    }
    for name, t in texts.items():
        vs.insert_chunks(workspace_id="w", document_id=uuid.uuid4().hex, filename=name,
                         chunks=[Chunk(text=t, page=1, chunk_index=0)], vectors=emb.embed_documents([t]))
    return vs, emb


def test_bm25_matches_other_word_forms(store):
    """Stemming: 'leaves' (query) -> 'leave' (document). Milvus Lite ka analyzer ye nahi karta."""
    vs, _ = store
    hits = vs.search(workspace_id="w", query_vector=None, query_text="how many leaves", top_k=3, mode="bm25")
    assert hits and hits[0].filename == "leave.pdf"


def test_bm25_finds_exact_identifiers(store):
    vs, _ = store
    hits = vs.search(workspace_id="w", query_vector=None, query_text="19530", top_k=3, mode="bm25")
    assert [h.filename for h in hits] == ["milvus.pdf"]


def test_hybrid_returns_fused_ranking(store):
    vs, emb = store
    q = "which port does milvus use"
    hits = vs.search(workspace_id="w", query_vector=emb.embed_query(q), query_text=q, top_k=3, mode="hybrid")
    assert hits[0].filename == "milvus.pdf"
    assert hits == sorted(hits, key=lambda h: h.score, reverse=True)


def test_stopword_only_query_falls_back_to_dense(store):
    vs, emb = store
    hits = vs.search(workspace_id="w", query_vector=emb.embed_query("what is the"),
                     query_text="what is the", top_k=3, mode="hybrid")
    assert len(hits) == 3       # BM25 ke paas koi token nahi: dense se jawab, error nahi


def test_retrieve_reranks_top_candidates(monkeypatch):
    """Pipeline: candidate_k (20) laao -> reranker -> top_k (5). Fake reranker se plumbing check."""
    from app import retrieval
    from app.schemas import Source

    calls = {}

    class FakeStore:
        def search(self, **kw):
            calls["search_top_k"] = kw["top_k"]
            return [Source(document_id=f"{i:032x}", filename=f"{i}.pdf", page=1, chunk_index=0,
                           score=1.0 / (i + 1), text=f"chunk {i}") for i in range(kw["top_k"])]

    class FakeReranker:
        model_name = "fake"

        def rerank(self, query, sources):
            calls["rerank_n"] = len(sources)
            return list(reversed(sources))       # "cross-encoder ne order badal diya"

    monkeypatch.setattr(retrieval, "get_vectorstore", lambda: FakeStore())
    monkeypatch.setattr(retrieval, "get_reranker", lambda: FakeReranker())
    out = retrieval.retrieve("w", "question", top_k=5)
    assert calls == {"search_top_k": 20, "rerank_n": 20}
    assert [s.filename for s in out] == ["19.pdf", "18.pdf", "17.pdf", "16.pdf", "15.pdf"]
