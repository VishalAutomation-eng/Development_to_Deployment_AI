"""Shared pytest fixtures: offline settings (hash embedder, extractive LLM, temp DBs)."""
import os

import pytest

from tests.helpers import ADMIN, JWT_SECRET


@pytest.fixture(scope="session", autouse=True)
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rag")
    os.environ.update({
        "RAG_EMBEDDING_PROVIDER": "hash",
        "RAG_LLM_PROVIDER": "extractive",   # .env mein ollama_url ho tab bhi tests network na chhuein
        "RAG_MILVUS_URI": str(tmp / "test_milvus.db"),
        "RAG_SQLITE_PATH": str(tmp / "meta.db"),
        "RAG_UPLOAD_DIR": str(tmp / "uploads"),
        "RAG_AGENT_CHECKPOINT_PATH": str(tmp / "agent_checkpoints.db"),
        "RAG_ADMIN_TOKEN": ADMIN,
        "RAG_JWT_SECRET": JWT_SECRET,
        "RAG_RETRIEVAL_MODE": "hybrid",    # tests BM25 + RRF path bhi chalate hain
        "RAG_RERANKER": "none",            # offline: model download nahi (reranker ka alag unit test)
        "RAG_TENANCY": "partition_key",
    })
    os.environ.pop("ANTHROPIC_API_KEY", None)
    (tmp / "uploads").mkdir()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:   # har test pe lifespan (startup/shutdown) chalta hai
        yield c
