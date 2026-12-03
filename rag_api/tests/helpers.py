"""Test helpers (shared by test_api.py and test_isolation.py)."""
import json
import time
import uuid

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ADMIN = "test-admin-token"
JWT_SECRET = "test-jwt-secret-0123456789abcdef0123456789abcdef"


def new_key(client, ws):
    r = client.post("/admin/keys", json={"workspace_id": ws},
                    headers={"Authorization": f"Bearer {ADMIN}"})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['api_key']}"}


def make_pdf(path, text: str):
    c = canvas.Canvas(str(path), pagesize=A4)
    c.drawString(72, 800, text)
    c.save()
    return path


def wait_job(client, auth, job_id, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/jobs/{job_id}", headers=auth).json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.05)
    raise TimeoutError(job_id)


def upload(client, auth, path, expect=202):
    with open(path, "rb") as f:
        r = client.post("/upload", headers=auth,
                        files={"file": (path.name, f, "application/pdf")})
    assert r.status_code == expect, r.text
    return r.json()


def chat(client, auth, q):
    events = []
    with client.stream("POST", "/chat", headers=auth, json={"question": q}) as r:
        assert r.status_code == 200
        ev = None
        for line in r.iter_lines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                events.append((ev, json.loads(line[5:].strip())))
    return events


def ws_name():
    return "ws_" + uuid.uuid4().hex[:8]   # har test ka apna workspace -> tests independent
