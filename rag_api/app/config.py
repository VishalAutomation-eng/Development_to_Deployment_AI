"""Saari settings ek jagah. Values .env file ya environment variables se override hoti hain.

Example:  RAG_CHUNK_SIZE=800 uvicorn app.main:app
"""
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=BASE_DIR / ".env", extra="ignore")

    # --- Storage ---
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    milvus_uri: str = str(BASE_DIR / "data" / "milvus_rag.db")  # Milvus Lite = local file
    # Task 3: schema badla (BM25 sparse field) -> naya collection. Startup pe purane documents
    # apne aap re-index hote hain (main.py lifespan -> reindex_missing).
    collection_name: str = "rag_chunks_v2"
    # Multi-tenancy (Task 3):
    #   "partition_key"            = ek collection, workspace_id partition key + filter (default)
    #   "collection_per_workspace" = har workspace ka alag collection (physical isolation)
    tenancy: str = "partition_key"
    sqlite_path: str = str(BASE_DIR / "data" / "rag_meta.db")  # Task 2: jobs/docs/keys

    # --- Auth (Task 2) ---
    # Admin token se hi naye workspace API keys bante hain. Khaali = admin endpoint band.
    admin_token: str = ""

    # --- Chunking ---
    chunk_size: int = 1000      # characters per chunk
    chunk_overlap: int = 150    # characters shared between neighbouring chunks

    # --- Embeddings ---
    # "service"   = aapki GPU Embedding Service (POST {url}/embed)
    # "fastembed" = local model (ONNX, no torch)
    # "hash"      = fake, offline, tests ke liye
    embedding_provider: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"   # service mode mein service khud model batati hai
    embedding_dim: int = 384
    # Aapke .env wale naam (EMBEDDING_SERVICE_URL) bhi chalte hain, RAG_ prefix wale bhi
    embedding_service_url: str = Field(
        default="", validation_alias=AliasChoices("RAG_EMBEDDING_SERVICE_URL", "EMBEDDING_SERVICE_URL"))

    # --- Retrieval ---
    top_k: int = 5
    # Task 3: "dense" (sirf vectors) | "bm25" (sirf keywords) | "hybrid" (dono + RRF fusion)
    retrieval_mode: str = "hybrid"
    candidate_k: int = 20       # hybrid ki har leg + reranker ko itne candidates (top-20 -> top-5)
    rrf_k: int = 60             # Reciprocal Rank Fusion constant: score = sum 1/(rrf_k + rank)
    bm25_stemming: bool = True  # Milvus Lite mein english stemmer nahi, isliye Python mein (app/text.py)
    # Cross-encoder re-ranker: "fastembed" (local ONNX) | "none"
    reranker: str = "fastembed"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # --- JWT auth (Task 3) --- khaali secret = JWT band (sirf API keys chalengi)
    jwt_secret: str = ""
    jwt_ttl_minutes: int = 30
    jwt_issuer: str = "rag-api"
    jwt_audience: str = "rag-api"

    # --- LLM ---
    # "auto" = ollama_url set ho to Ollama/vLLM, warna Anthropic key ho to Claude, warna extractive.
    # Explicit: "ollama" | "claude" | "extractive"
    llm_provider: str = "auto"
    llm_max_tokens: int = 4096
    # Claude
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "low"     # RAG Q&A ke liye low effort kaafi + fast
    # Self-hosted OpenAI-compatible server (vLLM / Ollama). Aapke .env ke naam bhi chalte hain.
    ollama_url: str = Field(default="", validation_alias=AliasChoices("RAG_OLLAMA_URL", "ollama_url", "OLLAMA_URL"))
    ollama_model: str = Field(default="gpt-oss:120b",
                              validation_alias=AliasChoices("RAG_OLLAMA_MODEL", "ollama_model", "OLLAMA_MODEL"))
    ollama_reasoning_effort: str = "low"   # gpt-oss reasoning: low | medium | high

    # --- Structured extraction (Task 4) ---
    # LLM = upar wala self-hosted server (ollama_url). URL na ho / llm_provider=extractive -> sirf regex fallback.
    extraction_max_attempts: int = 3     # 1 + 2 retries (aakhri attempt "medium" reasoning effort)
    extraction_guided: bool = True       # vLLM guided decoding (response_format json_schema)

    # --- Research agent (Task 5, LangGraph) --- guardrails
    agent_max_sub_questions: int = 4     # planner isse zyada tukde nahi kar sakta
    agent_top_k: int = 4                 # har sub-question ke liye chunks
    agent_max_steps: int = 20            # poore run mein node executions (resume ke baad bhi gine jaate hain)
    agent_max_revisions: int = 2         # human "revise" kitni baar bol sakta hai
    agent_token_budget: int = 40_000     # LLM tokens (prompt + completion + reasoning), poore run ke
    agent_timeout_s: float = 180         # ek segment (start -> approval pause, ya resume -> end) ka wall clock
    agent_checkpoint_path: str = str(BASE_DIR / "data" / "agent_checkpoints.db")  # paused runs restart ke baad bhi

    # --- Background ingestion ---
    ingestion_workers: int = 2
    max_upload_mb: int = 25


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.upload_dir.mkdir(parents=True, exist_ok=True)
    Path(s.milvus_uri).parent.mkdir(parents=True, exist_ok=True)
    return s
