"""Prometheus metrics (Phase 3: monitoring).

Do tarah ke metrics:
  1. HTTP metrics (automatic, prometheus-fastapi-instrumentator): har endpoint ka
     request count, status (2xx/4xx/5xx), latency. main.py mein setup.
  2. Business metrics (yahan): jo HTTP metrics nahi bata sakte.
     - /chat streaming hai: HTTP status hamesha 200 aata hai, chahe stream ke beech LLM fail ho.
       Isliye chat ka asli outcome + time-to-first-token + poore jawab ka time alag se.
     - Ingestion background mein hota hai: HTTP request (202) ke baad fail ho sakta hai.

Prometheus har 15s /metrics padhta hai; Grafana graphs aur alerts in par bante hain.
"""
from prometheus_client import Counter, Histogram

CHAT_REQUESTS = Counter(
    "rag_chat_requests_total",
    "Chat requests by final outcome",
    ["outcome"],  # ok | no_context | error | client_disconnected
)
CHAT_TIME_TO_FIRST_TOKEN = Histogram(
    "rag_chat_time_to_first_token_seconds",
    "Question aane se pehle LLM token tak ka time (user ko 'jawab shuru' kab dikha)",
    buckets=(0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 30),
)
CHAT_DURATION = Histogram(
    "rag_chat_duration_seconds",
    "Poora chat stream (retrieval + LLM) kitni der chala",
    buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300),
)

RETRIEVAL_DURATION = Histogram(
    "rag_retrieval_duration_seconds",
    "Retrieval stages ka time (Task 3): search = embed + Milvus (dense/BM25/hybrid), rerank = cross-encoder",
    ["stage"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)

INGESTION_JOBS = Counter(
    "rag_ingestion_jobs_total",
    "Background ingestion jobs by result",
    ["status"],  # completed | failed
)
INGESTION_DURATION = Histogram(
    "rag_ingestion_duration_seconds",
    "Ek PDF ka parse + chunk + embed + index time",
    buckets=(0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600),
)
INGESTED_CHUNKS = Counter("rag_ingested_chunks_total", "Total chunks indexed")

EXTRACTIONS = Counter(
    "rag_extractions_total",
    "Task 4: structured extraction results",
    ["doc_type", "status"],  # ok | ok_after_retry | needs_review | fallback | failed
)
EXTRACTION_ATTEMPTS = Histogram(
    "rag_extraction_attempts", "LLM attempts per extraction (1 = first try worked)",
    buckets=(1, 2, 3, 4, 5),
)
EXTRACTION_DURATION = Histogram(
    "rag_extraction_duration_seconds", "PDF text + LLM extraction (+ retries) time",
    buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120),
)

AGENT_RUNS = Counter(
    "rag_agent_runs_total",
    "Task 5: research agent segments by result (start -> pause, ya decision -> end)",
    ["status"],  # awaiting_approval | approved | rejected | stopped | timed_out | failed
)
AGENT_NODE_DURATION = Histogram(
    "rag_agent_node_duration_seconds", "LangGraph node ka time", ["node"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120),
)
AGENT_TOKENS = Counter("rag_agent_tokens_total", "Agent LLM tokens (prompt + completion)", ["node"])

# Labels pehle se bana do: series 0 se shuru ho, warna rate()/alerts ko pehla event aane tak data hi nahi milta
for _o in ("ok", "no_context", "error", "client_disconnected"):
    CHAT_REQUESTS.labels(_o)
for _s in ("completed", "failed"):
    INGESTION_JOBS.labels(_s)
for _s in ("ok", "ok_after_retry", "needs_review", "fallback", "failed"):
    EXTRACTIONS.labels("invoice", _s)
for _s in ("awaiting_approval", "approved", "rejected", "stopped", "timed_out", "failed"):
    AGENT_RUNS.labels(_s)
for _n in ("plan", "draft"):
    AGENT_TOKENS.labels(_n)
