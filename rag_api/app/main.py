"""FastAPI app: auth + jobs + documents + hybrid retrieval (Task 3) + extraction (Task 4) + agent (Task 5).

  POST   /admin/keys                                   (admin) workspace ke liye naya API key
  POST   /admin/users                                  (admin) naya user (JWT login ke liye)
  PUT    /admin/workspaces/{ws}/members/{user_id}      (admin) user ko workspace ka member banao
  DELETE /admin/workspaces/{ws}/members/{user_id}      (admin) membership hatao (turant asar)
  POST   /auth/token            user_id + password -> JWT (30 min)
  GET    /me                    kaun hoon, kis workspace mein
  POST   /upload                PDF -> 202 + job_id (duplicate content -> 200, naya job nahi)
  GET    /jobs/{job_id}         ingestion status (sirf apne workspace ka)
  GET    /jobs                  workspace ke jobs
  GET    /documents             list (?status=&limit=&offset=)
  GET    /documents/{id}
  DELETE /documents/{id}        chunks (Milvus) + file + row hatao
  POST   /chat                  SSE stream (hybrid search -> re-rank -> LLM)
  POST   /extract               PDF -> structured JSON (Task 4: invoice), retry + fallback
  POST   /documents/{id}/extract  uploaded document se extraction (apne workspace ka hi)
  POST   /search                sirf retrieval (LLM nahi): MCP server ka search tool (Task 5)
  POST   /agent/runs            research agent: plan -> retrieve -> draft -> RUKTA hai approval pe
  GET    /agent/runs            workspace ke runs
  GET    /agent/runs/{id}       state (draft, sub-questions, usage, guardrail)
  POST   /agent/runs/{id}/decision   approve | revise (+feedback) | reject -> graph resume
  GET    /health                (public)

Auth: `Bearer rag_...` (API key, ek workspace) YA `Bearer <JWT>` + `X-Workspace-ID` (membership check).
Workspace HAMESHA `Depends(current_workspace)` se aata hai, kabhi request body/form se nahi.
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
from fastapi import (Depends, FastAPI, File, Form, HTTPException, Path, Query, Request, Response,
                     UploadFile, status)
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from prometheus_fastapi_instrumentator import Instrumentator

from .agent import AgentRunner, InProcessSearch, RunConflict, RunView, get_agent_llm

from .auth import Principal, current_principal, current_workspace, issue_token, require_admin
from .config import get_settings
from .db import Database, get_db
from .embeddings import get_embedder
from .extraction import ExtractionResult, get_extractor
from .extraction.pdftext import pdf_text
from .extraction.schemas import DOC_TYPES
from .jobs import IngestionQueue, upload_path
from .llm import get_llm
from .metrics import (CHAT_DURATION, CHAT_REQUESTS, CHAT_TIME_TO_FIRST_TOKEN, EXTRACTION_ATTEMPTS,
                      EXTRACTION_DURATION, EXTRACTIONS)
from .reranker import get_reranker
from .retrieval import retrieve
from .schemas import (WORKSPACE_PATTERN, AgentDecision, AgentRunRequest, ChatRequest, CreateKeyRequest,
                      CreateKeyResponse, CreateUserRequest, DocumentInfo, HealthResponse, JobInfo,
                      JobStatus, SearchRequest, SearchResponse, TokenRequest, TokenResponse,
                      UploadResponse, WhoAmI)
from .vectorstore import get_vectorstore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    await asyncio.to_thread(get_embedder)
    await asyncio.to_thread(get_vectorstore)
    await asyncio.to_thread(get_reranker)  # cross-encoder model pehle hi load (pehla chat slow na ho)
    reindexed = await asyncio.to_thread(reindex_missing)
    app.state.queue = IngestionQueue(get_db(), s.ingestion_workers)
    await app.state.queue.start()          # atke hue jobs (aur re-index wale) yahin queue hote hain
    # Task 5: agent checkpoints (paused runs) SQLite file mein -> restart ke baad bhi approve ho sakte hain
    async with AsyncSqliteSaver.from_conn_string(s.agent_checkpoint_path) as checkpointer:
        app.state.agent = AgentRunner(get_db(), checkpointer, InProcessSearch(), get_agent_llm())
        log.info("ready: embedder=%s retrieval=%s reranker=%s tenancy=%s llm=%s agent_llm=%s reindex=%d",
                 s.embedding_provider, s.retrieval_mode, s.reranker, s.tenancy, get_llm().mode,
                 "yes" if get_agent_llm() else "offline", reindexed)
        yield
    await app.state.queue.stop()


def reindex_missing() -> int:
    """Task 3 migration: index ka schema/collection badla (BM25 field, tenancy strategy) to SQLite
    mein 'completed' documents naye index mein nahi hain. Unki original PDF disk par hai, isliye
    unhe queue mein wapas daal do: worker dobara parse + embed + index karega. Idempotent: jo
    document index mein already hai use chhoota nahi."""
    db, vs = get_db(), get_vectorstore()
    n = 0
    for doc in db.completed_documents():
        if not vs.has_document(workspace_id=doc["workspace_id"], document_id=doc["document_id"]):
            if upload_path(doc["document_id"]).exists():
                db.requeue_document(doc["document_id"])
                n += 1
            else:
                db.update_document(doc["document_id"], status="failed",
                                   error="re-index needed but original file is missing")
    if n:
        log.info("re-indexing %d documents into %s", n, vs.collection)
    return n


app = FastAPI(title="RAG API", version="0.5.0", lifespan=lifespan)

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


async def read_pdf_upload(file: UploadFile) -> bytes:
    """Extension + size + magic bytes. /upload aur /extract dono yahi use karte hain."""
    s = get_settings()
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(415, "Sirf PDF files allowed hain")
    data = await file.read()
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File {s.max_upload_mb} MB se badi hai")
    if not data.startswith(b"%PDF"):
        raise HTTPException(415, "File valid PDF nahi hai (magic bytes mismatch)")
    return data


# ---------------------------------------------------------------- admin / identity
@app.post("/admin/keys", response_model=CreateKeyResponse, status_code=201,
          dependencies=[Depends(require_admin)], tags=["admin"])
async def create_key(body: CreateKeyRequest) -> CreateKeyResponse:
    key = get_db().create_api_key(body.workspace_id, body.name)
    return CreateKeyResponse(workspace_id=body.workspace_id, api_key=key)


@app.post("/admin/users", status_code=201, dependencies=[Depends(require_admin)], tags=["admin"])
async def create_user(body: CreateUserRequest) -> dict:
    if not await asyncio.to_thread(get_db().create_user, body.user_id, body.password):
        raise HTTPException(409, "User already exists")
    return {"user_id": body.user_id}


_WS_PATH = Path(..., pattern=WORKSPACE_PATTERN)
_USER_PATH = Path(..., pattern=WORKSPACE_PATTERN)


@app.put("/admin/workspaces/{workspace_id}/members/{user_id}", status_code=204,
         dependencies=[Depends(require_admin)], tags=["admin"])
async def add_member(workspace_id: str = _WS_PATH, user_id: str = _USER_PATH) -> Response:
    db = get_db()
    if not db.user_active(user_id):
        raise HTTPException(404, "User not found")
    db.add_member(user_id, workspace_id)
    return Response(status_code=204)


@app.delete("/admin/workspaces/{workspace_id}/members/{user_id}", status_code=204,
            dependencies=[Depends(require_admin)], tags=["admin"])
async def remove_member(workspace_id: str = _WS_PATH, user_id: str = _USER_PATH) -> Response:
    if not get_db().remove_member(user_id, workspace_id):
        raise HTTPException(404, "Membership not found")
    return Response(status_code=204)


@app.post("/auth/token", response_model=TokenResponse, tags=["auth"])
async def login(body: TokenRequest) -> TokenResponse:
    """User login -> short-lived JWT. (Production mein ye kaam SSO/IdP karta hai: Okta, Auth0,
    Cognito; API sirf token verify karti hai. Yahan seekhne ke liye apna chhota issuer.)"""
    db = get_db()
    if not await asyncio.to_thread(db.authenticate, body.user_id, body.password):
        raise HTTPException(401, "Invalid user or password", headers={"WWW-Authenticate": "Bearer"})
    token, ttl = issue_token(body.user_id)
    return TokenResponse(access_token=token, expires_in=ttl,
                         workspaces=db.workspaces_for_user(body.user_id))


@app.get("/me", response_model=WhoAmI)
async def me(p: Principal = Depends(current_principal)) -> WhoAmI:
    return WhoAmI(workspace_id=p.workspace_id, auth=p.auth, user_id=p.user_id)


# ---------------------------------------------------------------- upload / jobs
@app.post("/upload", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload(
    request: Request,
    response: Response,
    file: UploadFile = File(..., description="PDF file"),
    ws: str = Depends(current_workspace),
) -> UploadResponse:
    db = get_db()
    data = await read_pdf_upload(file)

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


# ---------------------------------------------------------------- structured extraction (Task 4)
_DOC_TYPE = f"^({'|'.join(DOC_TYPES)})$"


async def run_extraction(src: bytes | str, doc_type: str) -> ExtractionResult:
    started = time.perf_counter()
    try:
        text = await asyncio.to_thread(pdf_text, src)
    except Exception as e:
        raise HTTPException(422, f"PDF padh nahi paaye: {type(e).__name__}")
    if not text.strip():
        # scanned PDF: text layer nahi. LLM ko khaali text dena = hallucination ka nyota.
        raise HTTPException(422, "PDF mein text nahi mila (scanned image?). OCR abhi support nahi hai.")
    res = await get_extractor().extract(text, doc_type)
    EXTRACTIONS.labels(doc_type, res.status).inc()
    EXTRACTION_ATTEMPTS.observe(len(res.attempts))
    EXTRACTION_DURATION.observe(time.perf_counter() - started)
    log.info("extraction doc_type=%s status=%s attempts=%d", doc_type, res.status, len(res.attempts))
    return res


@app.post("/extract", response_model=ExtractionResult, tags=["extraction"])
async def extract(
    file: UploadFile = File(..., description="PDF file"),
    doc_type: str = Form("invoice", pattern=_DOC_TYPE),
    ws: str = Depends(current_workspace),
) -> ExtractionResult:
    """PDF -> validated JSON. Hamesha 200 + `status`: ok | ok_after_retry | needs_review | fallback | failed.
    (Extraction "fail" hona bhi ek valid jawab hai: client status dekh ke human review mein bheje.)"""
    return await run_extraction(await read_pdf_upload(file), doc_type)


@app.post("/documents/{document_id}/extract", response_model=ExtractionResult, tags=["extraction"])
async def extract_document(document_id: str, doc_type: str = Query("invoice", pattern=_DOC_TYPE),
                           ws: str = Depends(current_workspace)) -> ExtractionResult:
    _owned_doc(get_db(), ws, document_id=document_id)      # dusre workspace ka -> 404
    path = upload_path(document_id)
    if not path.exists():
        raise HTTPException(404, "Original file not found")
    return await run_extraction(str(path), doc_type)


# ---------------------------------------------------------------- search + agent (Task 5)
@app.post("/search", response_model=SearchResponse, tags=["agent"])
async def search(req: SearchRequest, ws: str = Depends(current_workspace)) -> SearchResponse:
    """Wahi retrieval jo /chat use karta hai (hybrid + rerank), bina LLM ke. MCP tool ka backend."""
    sources = await asyncio.to_thread(retrieve, ws, req.query, req.top_k)
    return SearchResponse(query=req.query, results=sources)


def agent_runner(request: Request) -> AgentRunner:
    return request.app.state.agent


_RUN_ID = Path(..., pattern=r"^[0-9a-f]{32}$")


@app.post("/agent/runs", response_model=RunView, status_code=201, tags=["agent"])
async def start_agent_run(req: AgentRunRequest, ws: str = Depends(current_workspace),
                          runner: AgentRunner = Depends(agent_runner)) -> RunView:
    """Graph approval node pe RUK ke lautata hai: `status=awaiting_approval` + `draft`.
    Phir POST /agent/runs/{id}/decision. Status `timed_out` / `failed` / `stopped` bhi 201 hi hai:
    run bana, uska nateeja body mein."""
    return await runner.start(ws, req.question)


@app.get("/agent/runs", tags=["agent"])
async def list_agent_runs(ws: str = Depends(current_workspace),
                          runner: AgentRunner = Depends(agent_runner)) -> list[dict]:
    return runner.list(ws)


@app.get("/agent/runs/{run_id}", response_model=RunView, tags=["agent"])
async def get_agent_run(run_id: str = _RUN_ID, ws: str = Depends(current_workspace),
                        runner: AgentRunner = Depends(agent_runner)) -> RunView:
    view = await runner.get(ws, run_id)
    if view is None:
        raise HTTPException(404, "Not found")
    return view


@app.post("/agent/runs/{run_id}/decision", response_model=RunView, tags=["agent"])
async def decide_agent_run(body: AgentDecision, run_id: str = _RUN_ID, ws: str = Depends(current_workspace),
                           runner: AgentRunner = Depends(agent_runner)) -> RunView:
    """HUMAN APPROVAL. approve -> final report; revise + feedback -> naya draft, phir se pause;
    reject -> band. Do baar decide (ya chalte run pe) -> 409."""
    try:
        view = await runner.decide(ws, run_id, body.action, body.feedback)
    except RunConflict as e:
        raise HTTPException(409, str(e))
    if view is None:
        raise HTTPException(404, "Not found")
    return view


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
        # Task 3: hybrid (dense + BM25, RRF) -> cross-encoder re-rank. Workspace auth se aata hai.
        sources = await asyncio.to_thread(retrieve, ws, req.question, req.top_k or s.top_k)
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
    return HealthResponse(status="ok", llm_mode=get_llm().mode, embedding_provider=s.embedding_provider,
                          retrieval_mode=s.retrieval_mode, reranker=s.reranker, tenancy=s.tenancy)
