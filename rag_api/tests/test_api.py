"""End-to-end tests (Task 1 + Task 2). Offline: hash embedder + extractive LLM, temp DBs.
Run:  pytest -q
"""
import shutil
import uuid

from tests.helpers import (ADMIN, chat, make_pdf, new_key, upload, wait_job,  # noqa: F401
                           ws_name)


# ------------------------------------------------------------------ Task 1 behaviour
def test_upload_ingest_and_stream(client, tmp_path):
    auth = new_key(client, ws_name())
    res = upload(client, auth, make_pdf(tmp_path / "leave.pdf", "Employees get 24 days of annual leave."))
    assert res["status"] == "queued"
    job = wait_job(client, auth, res["job_id"])
    assert job["status"] == "completed" and job["num_chunks"] >= 1

    events = chat(client, auth, "how many days annual leave")
    names = [e for e, _ in events]
    assert names[0] == "sources" and names[-1] == "done"
    assert names.count("token") > 1
    assert events[0][1][0]["filename"] == "leave.pdf"


def test_validation(client, tmp_path):
    auth = new_key(client, ws_name())
    txt = tmp_path / "a.txt"
    txt.write_text("hi")
    with open(txt, "rb") as f:
        assert client.post("/upload", headers=auth, files={"file": ("a.txt", f)}).status_code == 415
    r = client.post("/admin/keys", json={"workspace_id": 'x" or 1==1'},
                    headers={"Authorization": f"Bearer {ADMIN}"})
    assert r.status_code == 422


def test_empty_workspace(client):
    events = chat(client, new_key(client, ws_name()), "anything")
    assert events[0] == ("sources", [])
    assert events[-1][1]["finish_reason"] == "no_context"


# ------------------------------------------------------------------ Task 2: auth
def test_auth_required(client):
    assert client.post("/chat", json={"question": "q"}).status_code == 401
    assert client.get("/documents").status_code == 401
    bad = {"Authorization": "Bearer rag_not_a_real_key"}
    assert client.post("/chat", headers=bad, json={"question": "q"}).status_code == 401
    health = client.get("/health")                          # public
    assert health.status_code == 200
    assert health.json()["retrieval_mode"] == "hybrid"


def test_admin_token_required(client):
    assert client.post("/admin/keys", json={"workspace_id": "x"}).status_code == 401
    r = client.post("/admin/keys", json={"workspace_id": "x"},
                    headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401


def test_body_workspace_id_is_ignored(client, tmp_path):
    """Task 1 ka hole: body mein workspace_id bhej ke dusre ka data. Ab key hi decide karti hai."""
    victim_ws = ws_name()
    victim = new_key(client, victim_ws)
    wait_job(client, victim, upload(client, victim,
             make_pdf(tmp_path / "secret.pdf", "Project zebra code is purple banana."))["job_id"])

    attacker = new_key(client, ws_name())
    with client.stream("POST", "/chat", headers=attacker,
                       json={"question": "project zebra code", "workspace_id": victim_ws}) as r:
        body = "".join(r.iter_text())
    assert "secret.pdf" not in body

    assert chat(client, victim, "project zebra code")[0][1][0]["filename"] == "secret.pdf"


def test_cross_workspace_resources_404(client, tmp_path):
    a, b = new_key(client, ws_name()), new_key(client, ws_name())
    res = upload(client, a, make_pdf(tmp_path / "a.pdf", "alpha document"))
    wait_job(client, a, res["job_id"])
    assert client.get(f"/jobs/{res['job_id']}", headers=b).status_code == 404
    assert client.get(f"/documents/{res['document_id']}", headers=b).status_code == 404
    assert client.delete(f"/documents/{res['document_id']}", headers=b).status_code == 404
    assert client.get("/documents", headers=b).json() == []


def test_revoked_key(client):
    from app.db import get_db
    raw = get_db().create_api_key(ws_name())
    auth = {"Authorization": f"Bearer {raw}"}
    assert client.get("/me", headers=auth).status_code == 200
    get_db().revoke_api_key(raw)
    assert client.get("/me", headers=auth).status_code == 401


# ------------------------------------------------------------------ Task 2: documents
def test_list_and_delete_document(client, tmp_path):
    auth = new_key(client, ws_name())
    keep = upload(client, auth, make_pdf(tmp_path / "keep.pdf", "the cafeteria opens at nine"))
    gone = upload(client, auth, make_pdf(tmp_path / "gone.pdf", "the parking lot closes at midnight"))
    wait_job(client, auth, keep["job_id"])
    wait_job(client, auth, gone["job_id"])

    docs = client.get("/documents", headers=auth).json()
    assert {d["filename"] for d in docs} == {"keep.pdf", "gone.pdf"}
    assert client.get("/documents?status=completed&limit=1", headers=auth).json().__len__() == 1

    assert client.delete(f"/documents/{gone['document_id']}", headers=auth).status_code == 204
    assert client.get(f"/documents/{gone['document_id']}", headers=auth).status_code == 404

    sources = chat(client, auth, "parking lot closes midnight")[0][1]
    assert all(s["document_id"] != gone["document_id"] for s in sources)   # vectors bhi gaye
    assert {s["filename"] for s in sources} == {"keep.pdf"}


def test_duplicate_upload_is_idempotent(client, tmp_path):
    auth = new_key(client, ws_name())
    pdf = make_pdf(tmp_path / "dup.pdf", "duplicate content check")
    first = upload(client, auth, pdf)
    wait_job(client, auth, first["job_id"])
    second = upload(client, auth, pdf, expect=200)
    assert second["duplicate"] is True and second["document_id"] == first["document_id"]
    assert len(client.get("/documents", headers=auth).json()) == 1

    # dusre workspace mein same file -> duplicate NAHI (dedup workspace-scoped hai)
    other = new_key(client, ws_name())
    assert upload(client, other, pdf)["duplicate"] is False


# ------------------------------------------------------------------ Task 2: persistence
def test_status_survives_restart(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        auth = new_key(c, ws_name())
        res = upload(c, auth, make_pdf(tmp_path / "p.pdf", "persistent status"))
        wait_job(c, auth, res["job_id"])
    with TestClient(app) as c:                      # "server restart"
        job = c.get(f"/jobs/{res['job_id']}", headers=auth).json()
        assert job["status"] == "completed"


def test_stuck_job_recovered_on_restart(tmp_path):
    """Server 'processing' ke beech mara: row atki hai, Milvus mein aadhe chunks bhi ho sakte hain.
    Startup recovery dobara chalaye, aur idempotency se duplicate chunks na bane."""
    from fastapi.testclient import TestClient
    from app.db import get_db
    from app.embeddings import get_embedder
    from app.ingestion.chunker import Chunk
    from app.jobs import upload_path
    from app.main import app
    from app.vectorstore import get_vectorstore

    ws = ws_name()
    db = get_db()
    raw = db.create_api_key(ws)
    auth = {"Authorization": f"Bearer {raw}"}
    doc_id = uuid.uuid4().hex
    shutil.copy(make_pdf(tmp_path / "s.pdf", "recovered after crash"), upload_path(doc_id))
    db.create_document(document_id=doc_id, job_id=uuid.uuid4().hex, workspace_id=ws,
                       filename="s.pdf", sha256="x" * 64)
    db.update_document(doc_id, status="processing", stage="indexing")
    # crash se pehle ka ek "half-written" chunk
    vs = get_vectorstore()
    vs.insert_chunks(workspace_id=ws, document_id=doc_id, filename="s.pdf",
                     chunks=[Chunk("stale partial chunk", 1, 0)],
                     vectors=get_embedder().embed_documents(["stale partial chunk"]))

    with TestClient(app) as c:
        job = wait_job(c, auth, db.get_document(doc_id)["job_id"])
        assert job["status"] == "completed"
        assert vs.count(ws) == job["num_chunks"]     # stale chunk hat gaya, duplicate nahi


# ------------------------------------------------------------------ Phase 3: monitoring
def _metric(text: str, line_prefix: str) -> float:
    for line in text.splitlines():
        if line.startswith(line_prefix):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


def test_metrics_endpoint_counts_chat_and_ingestion(client, tmp_path):
    before = client.get("/metrics").text
    auth = new_key(client, ws_name())
    res = upload(client, auth, make_pdf(tmp_path / "m.pdf", "Metrics are scraped by Prometheus."))
    assert wait_job(client, auth, res["job_id"])["status"] == "completed"
    chat(client, auth, "who scrapes metrics")

    r = client.get("/metrics")
    assert r.status_code == 200
    after = r.text
    ok = 'rag_chat_requests_total{outcome="ok"}'
    done = 'rag_ingestion_jobs_total{status="completed"}'
    assert _metric(after, ok) == _metric(before, ok) + 1
    assert _metric(after, done) == _metric(before, done) + 1
    assert 'http_requests_total{handler="/upload"' in after     # automatic HTTP metrics
    assert 'handler="/health"' not in after                    # healthcheck noise excluded
