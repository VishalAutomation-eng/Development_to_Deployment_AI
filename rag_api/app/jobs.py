"""Background ingestion — Task 2 version: status SQLite mein, restart-safe, idempotent.

Flow (same as Task 1):
  POST /upload  ->  file disk pe  ->  documents row (status=queued)  ->  queue.put(document_id)
                ->  turant 202
  worker        ->  parse -> chunk -> embed -> Milvus  ->  row update

Task 2 mein kya badla:
  1. Persistent status: JobStore dict ki jagah SQLite (`db.py`). Restart ke baad bhi
     GET /jobs/{id} sahi status batata hai.
  2. Restart recovery: startup pe jo rows 'queued'/'processing' mein atki thi (server
     beech mein mar gaya), unhe dobara queue mein daalte hain.
  3. Idempotent ingestion: indexing se pehle us document ke purane chunks DELETE.
     Job aadha chal ke crash hua ho aur retry ho, to duplicate chunks nahi banenge.
     "At-least-once" queue + idempotent worker = effectively exactly-once result.
  4. Delete-during-ingestion: worker har stage ke baad check karta hai ki row abhi
     bhi hai; user ne delete kar diya to kaam chhod deta hai.

Queue khud abhi bhi in-memory (asyncio.Queue) hai — par source of truth DB hai, isliye
queue khoye to bhi recovery DB se ho jaati hai. Production: Redis/SQS + Celery/Arq.
"""
import asyncio
import logging
import time
from pathlib import Path

from .config import get_settings
from .db import Database
from .embeddings import get_embedder
from .ingestion.chunker import chunk_pages
from .ingestion.parser import parse_pdf
from .metrics import INGESTED_CHUNKS, INGESTION_DURATION, INGESTION_JOBS
from .schemas import JobStatus
from .vectorstore import get_vectorstore

log = logging.getLogger("rag.jobs")


def upload_path(document_id: str) -> Path:
    return get_settings().upload_dir / f"{document_id}.pdf"


class DocumentDeleted(Exception):
    """Ingestion ke beech user ne document delete kar diya."""


async def run_ingestion(document_id: str, db: Database) -> None:
    s = get_settings()
    doc = db.get_document(document_id)
    if doc is None:
        return
    ws = doc["workspace_id"]
    vs = get_vectorstore()

    started = time.perf_counter()

    def step(**changes) -> None:
        if db.get_document(document_id) is None:
            raise DocumentDeleted
        db.update_document(document_id, **changes)

    try:
        step(status=JobStatus.processing.value, stage="parsing", error=None)
        pages = await asyncio.to_thread(parse_pdf, upload_path(document_id))
        if not pages:
            raise ValueError("PDF mein extractable text nahi mila (scanned PDF? OCR chahiye)")

        step(stage="chunking", num_pages=len(pages))
        chunks = chunk_pages(pages, s.chunk_size, s.chunk_overlap)

        step(stage="embedding", num_chunks=len(chunks))
        vectors = await asyncio.to_thread(get_embedder().embed_documents, [c.text for c in chunks])

        step(stage="indexing")
        # idempotency: pichli adhuri koshish ke chunks pehle saaf
        await asyncio.to_thread(vs.delete_document, workspace_id=ws, document_id=document_id)
        await asyncio.to_thread(
            vs.insert_chunks, workspace_id=ws, document_id=document_id,
            filename=doc["filename"], chunks=chunks, vectors=vectors,
        )
        step(status=JobStatus.completed.value, stage="done")
        INGESTION_JOBS.labels("completed").inc()
        INGESTION_DURATION.observe(time.perf_counter() - started)
        INGESTED_CHUNKS.inc(len(chunks))
        log.info("ingested %s (%d chunks) ws=%s", doc["filename"], len(chunks), ws)
    except DocumentDeleted:
        log.info("document %s deleted during ingestion; cleaning up", document_id)
        await asyncio.to_thread(vs.delete_document, workspace_id=ws, document_id=document_id)
    except Exception as e:  # job fail ho, worker nahi marna chahiye
        log.exception("ingestion failed for %s", document_id)
        INGESTION_JOBS.labels("failed").inc()
        if db.get_document(document_id) is not None:
            db.update_document(document_id, status=JobStatus.failed.value,
                               error=f"{type(e).__name__}: {e}")


class IngestionQueue:
    def __init__(self, db: Database, num_workers: int):
        self.db = db
        self.num_workers = num_workers
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self._workers: list[asyncio.Task] = []

    async def start(self) -> int:
        """Workers start + atke hue jobs recover. Returns kitne recover hue."""
        self._workers = [asyncio.create_task(self._worker()) for _ in range(self.num_workers)]
        stuck = self.db.unfinished_documents()
        for doc in stuck:
            self.db.update_document(doc["document_id"], status=JobStatus.queued.value, stage="queued")
            await self.queue.put(doc["document_id"])
        if stuck:
            log.info("recovered %d unfinished ingestion jobs", len(stuck))
        return len(stuck)

    async def stop(self) -> None:
        for w in self._workers:
            w.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)

    async def enqueue(self, document_id: str) -> None:
        await self.queue.put(document_id)

    async def wait_idle(self) -> None:
        """Tests ke liye: queue khaali hone tak ruko."""
        await self.queue.join()

    async def _worker(self) -> None:
        while True:
            document_id = await self.queue.get()
            try:
                await run_ingestion(document_id, self.db)
            finally:
                self.queue.task_done()
