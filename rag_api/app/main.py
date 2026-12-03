"""FastAPI app — Task 2: auth + persistent jobs + document management.

  POST   /admin/keys            (admin token)  workspace ke liye naya API key
  GET    /me                    key kis workspace ki hai
  POST   /upload                PDF -> 202 + job_id (duplicate content -> 200, naya job nahi)
  GET    /jobs/{job_id}         ingestion status (sirf apne workspace ka)
  GET    /jobs                  workspace ke jobs
  GET    /documents             list (?status=&limit=&offset=)
  GET    /documents/{id}
  DELETE /documents/{id}        chunks (Milvus) + file + row hatao
  POST   /chat                  SSE stream
  GET    /health                (public)

Workspace HAMESHA `Depends(current_workspace)` se aata hai — kabhi request body/form se nahi.
Dusre workspace ka resource maango to 404 (403 nahi): "exist karta hai" ye bhi leak na ho.

Run:  RAG_ADMIN_TOKEN=secret uvicorn app.main:app --port 8010
"""
import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anthropic
from fastapi import (Depends, FastAPI, File, HTTPException, Query, Request, Response,
                     UploadFile, status)
from fastapi.responses import StreamingResponse
from prometheus_fastapi_instrumentator import Instrumentator

from .auth import current_workspace, require_admin
from .config import get_settings
from .db import Database, get_db
from .embeddings import get_embedder
from .jobs import IngestionQueue, upload_path
from .llm import get_llm
from .metrics import CHAT_DURATION, CHAT_REQUESTS, CHAT_TIME_TO_FIRST_TOKEN
from .schemas import (ChatRequest, CreateKeyRequest, CreateKeyResponse, DocumentInfo,
                      HealthResponse, JobInfo, JobStatus, UploadResponse, WhoAmI)
from .vectorstore import get_vectorstore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    await asyncio.to_thread(get_embedder)
    await asyncio.to_thread(get_vectorstore)
    app.state.queue = IngestionQueue(get_db(), s.ingestion_workers)
    await app.state.queue.start()          # atke hue jobs bhi yahin recover hote hain
    log.info("ready: embedder=%s llm=%s", s.embedding_provider, get_llm().mode)
    yield
    await app.state.queue.stop()


app = FastAPI(title="RAG API", version="0.2.0", lifespan=lifespan)

# Prometheus: har endpoint ka request count / status / latency -> GET /metrics
# /health ko gin'na nahi (Docker har 30s ping karta hai, graphs mein noise).
# /metrics sirf andar ke Docker network ke liye hai: Nginx ise bahar se block karta hai.
Instrumentator(excluded_handlers=["/metrics", "/health"]).instrument(app).expose(
    app, include_in_schema=False)


def _owned_doc(db: Database, ws: str, *, document_id: str | None = None,
               job_id: str | None = None) -> dict:
    doc = db.get_document(document_id) if document_id else db.get_by_job(job_id)
    if doc is None or doc["workspace_id"] != ws:
        raise HTTPException(404, "Not found")
    return doc


# ---------------------------------------------------------------- admin / identity
@app.post("/admin/keys", response_model=CreateKeyResponse, status_code=201,
          dependencies=[Depends(require_admin)], tags=["admin"])
async def create_key(body: CreateKeyRequest) -> CreateKeyResponse:
    key = get_db().create_api_key(body.workspace_id, body.name)
    return CreateKeyResponse(workspace_id=body.workspace_id, api_key=key)


@app.get("/me", response_model=WhoAmI)
async def me(ws: str = Depends(current_workspace)) -> WhoAmI:
    return WhoAmI(workspace_id=ws)


# ---------------------------------------------------------------- upload / jobs
@app.post("/upload", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload(
    request: Request,
    response: Response,
    file: UploadFile = File(..., description="PDF file"),
    ws: str = Depends(current_workspace),
) -> UploadResponse:
    s = get_settings()
    db = get_db()
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(415, "Sirf PDF files allowed hain")

    data = await file.read()
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File {s.max_upload_mb} MB se badi hai")
    if not data.startswith(b"%PDF"):
        raise HTTPException(415, "File valid PDF nahi hai (magic bytes mismatch)")

    # Dedup: same workspace mein same content dobara upload -> purana document lautao.
    # Retry karne wale clients (network timeout ke baad) ke liye upload idempotent ban jaata hai.
    sha = await asyncio.to_thread(lambda: hashlib.sha256(data).hexdigest())
    dup = db.find_duplicate(ws, sha)
    if dup:
        response.status_code = status.HTTP_200_OK
        return UploadResponse(
            job_id=dup["job_id"], document_id=dup["document_id"], workspace_id=ws,
            filename=dup["filename"], status=dup["status"],
            status_url=f"/jobs/{dup['job_id']}", duplicate=True)

    document_id = uuid.uuid4().hex
    await asyncio.to_thread(upload_path(document_id).write_bytes, data)
    doc = db.create_document(document_id=document_id, job_id=uuid.uuid4().hex,
                             workspace_id=ws, filename=file.filename, sha256=sha)
    await request.app.state.queue.enqueue(document_id)

    return UploadResponse(
        job_id=doc["job_id"], document_id=document_id, workspace_id=ws,
        filename=file.filename, status=JobStatus.queued, status_url=f"/jobs/{doc['job_id']}")


@app.get("/jobs/{job_id}", response_model=JobInfo)
async def get_job(job_id: str, ws: str = Depends(current_workspace)) -> JobInfo:
    return JobInfo(**_owned_doc(get_db(), ws, job_id=job_id))


@app.get("/jobs", response_model=list[JobInfo])
async def list_jobs(ws: str = Depends(current_workspace)) -> list[JobInfo]:
    return [JobInfo(**d) for d in get_db().list_documents(ws, limit=500)]


# ---------------------------------------------------------------- documents
@app.get("/documents", response_model=list[DocumentInfo])
async def list_documents(
    ws: str = Depends(current_workspace),
    status_: JobStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[DocumentInfo]:
    rows = get_db().list_documents(ws, status_.value if status_ else None, limit, offset)
    return [DocumentInfo(**d) for d in rows]


@app.get("/documents/{document_id}", response_model=DocumentInfo)
async def get_document(document_id: str, ws: str = Depends(current_workspace)) -> DocumentInfo:
    return DocumentInfo(**_owned_doc(get_db(), ws, document_id=document_id))


@app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: str, ws: str = Depends(current_workspace)) -> Response:
    db = get_db()
    _owned_doc(db, ws, document_id=document_id)
    # Order matters: pehle DB row -> chalta hua worker agle step pe ruk jaayega
    # (aur jo chunks usne daale, khud saaf karega). Phir vectors, phir file.
    db.delete_document(document_id)
    await asyncio.to_thread(get_vectorstore().delete_document,
                            workspace_id=ws, document_id=document_id)
    upload_path(document_id).unlink(missing_ok=True)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------- chat (SSE)
def sse(event: str, data) -> str:
    """SSE wire format:  'event: <name>\\ndata: <json>\\n\\n'  (blank line = event end)."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def chat_events(req: ChatRequest, ws: str, request: Request) -> AsyncIterator[str]:
    s = get_settings()
    started = time.perf_counter()
    first_token = True
    # Default: stream beech mein band hua (client gaya / cancel). Neeche sahi outcome set hota hai.
    outcome = "client_disconnected"
    try:
        qvec = await asyncio.to_thread(get_embedder().embed_query, req.question)
        sources = await asyncio.to_thread(
            get_vectorstore().search,
            workspace_id=ws, query_vector=qvec, top_k=req.top_k or s.top_k,
        )
        yield sse("sources", [src.model_dump() for src in sources])

        if not sources:
            yield sse("token", {"text": "Is workspace mein abhi koi indexed document nahi hai."})
            yield sse("done", {"finish_reason": "no_context"})
            outcome = "no_context"
            return

        async for piece in get_llm().stream_answer(req.question, sources):
            if await request.is_disconnected():
                log.info("client disconnected, stopping stream")
                return
            if first_token:
                CHAT_TIME_TO_FIRST_TOKEN.observe(time.perf_counter() - started)
                first_token = False
            yield sse("token", {"text": piece})
        yield sse("done", {"finish_reason": "stop"})
        outcome = "ok"

    except anthropic.APIError as e:
        outcome = "error"
        log.exception("LLM error")
        yield sse("error", {"message": f"LLM error: {e.__class__.__name__}"})
    except Exception as e:
        outcome = "error"
        log.exception("chat failed")
        yield sse("error", {"message": f"{type(e).__name__}: {e}"})
    finally:
        CHAT_REQUESTS.labels(outcome).inc()
        CHAT_DURATION.observe(time.perf_counter() - started)


@app.post("/chat")
async def chat(req: ChatRequest, request: Request,
               ws: str = Depends(current_workspace)) -> StreamingResponse:
    # Auth stream shuru hone SE PEHLE hota hai -> galat key pe proper 401 milta hai
    return StreamingResponse(
        chat_events(req, ws, request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    s = get_settings()
    return HealthResponse(status="ok", llm_mode=get_llm().mode, embedding_provider=s.embedding_provider)
