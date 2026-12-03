"""Task 3: workspace isolation tests.

Scenario: Alice sirf workspace A ki member hai. Workspace B mein ek secret document hai.
Alice (aur koi bhi attacker) har raaste se B ka data maangne ki koshish karta hai: sab fail hona chahiye.
Saath mein positive control: B ka asli member (Bob) wahi secret dekh sakta hai, warna "fail" ka
matlab sirf "search toota hua hai" bhi ho sakta tha.

Do layers test hoti hain:
  1. API layer: JWT + membership (Q12 fix), API keys, header tampering, token tampering.
  2. Storage layer: VectorStore khud, DONO tenancy strategies x TEENO retrieval modes.
"""
import time
import uuid
from datetime import datetime, timedelta, timezone

import jwt
import pytest

from tests.helpers import ADMIN, JWT_SECRET, chat, make_pdf, new_key, upload, wait_job, ws_name

SECRET_TEXT = "Project zebra launch code is purple banana seven."
ADMIN_H = {"Authorization": f"Bearer {ADMIN}"}


def create_user(client, user_id: str, password: str = "correct-horse-battery") -> None:
    assert client.post("/admin/users", json={"user_id": user_id, "password": password},
                       headers=ADMIN_H).status_code == 201


def add_member(client, user_id: str, ws: str) -> None:
    assert client.put(f"/admin/workspaces/{ws}/members/{user_id}", headers=ADMIN_H).status_code == 204


def login(client, user_id: str, password: str = "correct-horse-battery") -> str:
    r = client.post("/auth/token", json={"user_id": user_id, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def jwt_headers(token: str, ws: str | None) -> dict:
    h = {"Authorization": f"Bearer {token}"}
    if ws is not None:
        h["X-Workspace-ID"] = ws
    return h


def chat_status_and_body(client, headers: dict, question: str) -> tuple[int, str]:
    with client.stream("POST", "/chat", headers=headers, json={"question": question}) as r:
        return r.status_code, "".join(r.iter_text())


@pytest.fixture
def world(client, tmp_path):
    """Workspace A (Alice) + workspace B (Bob, secret document)."""
    ws_a, ws_b = ws_name(), ws_name()
    alice, bob = "alice_" + uuid.uuid4().hex[:6], "bob_" + uuid.uuid4().hex[:6]
    for u in (alice, bob):
        create_user(client, u)
    add_member(client, alice, ws_a)
    add_member(client, bob, ws_b)

    b_key = new_key(client, ws_b)
    secret = upload(client, b_key, make_pdf(tmp_path / "zebra_secret.pdf", SECRET_TEXT))
    assert wait_job(client, b_key, secret["job_id"])["status"] == "completed"
    a_key = new_key(client, ws_a)
    own = upload(client, a_key, make_pdf(tmp_path / "alice_notes.pdf", "Alice team notes about zebra crossings."))
    assert wait_job(client, a_key, own["job_id"])["status"] == "completed"
    return {"a": ws_a, "b": ws_b, "alice": alice, "bob": bob, "a_key": a_key, "b_key": b_key,
            "secret": secret, "alice_token": login(client, alice), "bob_token": login(client, bob)}


# ====================================================================== the main test
def test_user_of_workspace_a_cannot_read_workspace_b(client, world):
    """THE Task 3 test: A ka user B ka data har raaste se maange, sab fail."""
    alice = world["alice_token"]
    secret = world["secret"]

    # 1. Seedha maango: JWT valid hai, lekin B ki member nahi -> 403, koi data nahi
    code, body = chat_status_and_body(client, jwt_headers(alice, world["b"]), "project zebra launch code")
    assert code == 403 and "purple banana" not in body
    assert client.get("/documents", headers=jwt_headers(alice, world["b"])).status_code == 403
    assert client.get(f"/jobs/{secret['job_id']}", headers=jwt_headers(alice, world["b"])).status_code == 403

    # 2. Apne workspace ke context se B ke resource IDs maango -> 404 (exist karta hai ye bhi nahi pata)
    a_ctx = jwt_headers(alice, world["a"])
    assert client.get(f"/jobs/{secret['job_id']}", headers=a_ctx).status_code == 404
    assert client.get(f"/documents/{secret['document_id']}", headers=a_ctx).status_code == 404
    assert client.delete(f"/documents/{secret['document_id']}", headers=a_ctx).status_code == 404

    # 3. Apne workspace mein search karo (body mein B ka naam bhi daalo): retrieval B tak nahi pahunchta
    with client.stream("POST", "/chat", headers=a_ctx,
                       json={"question": "project zebra launch code purple banana",
                             "workspace_id": world["b"]}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())
    assert "zebra_secret.pdf" not in body and "purple banana seven" not in body
    assert "alice_notes.pdf" in body                       # apna data mil raha hai: search zinda hai

    # 4. Alice ki apni API key + B ka header -> 403 (key workspace se bandhi hai)
    assert client.get("/documents", headers={**world["a_key"], "X-Workspace-ID": world["b"]}).status_code == 403

    # Positive control: Bob (B ka member) wahi secret dekh sakta hai
    events = chat(client, jwt_headers(world["bob_token"], world["b"]), "project zebra launch code")
    assert events[0][1][0]["filename"] == "zebra_secret.pdf"


# ====================================================================== JWT details
def test_jwt_requires_workspace_header(client, world):
    r = client.get("/me", headers=jwt_headers(world["alice_token"], None))
    assert r.status_code == 400
    me = client.get("/me", headers=jwt_headers(world["alice_token"], world["a"])).json()
    assert me == {"workspace_id": world["a"], "auth": "jwt", "user_id": world["alice"]}


def test_nonexistent_and_foreign_workspace_look_identical(client, world):
    """Workspace naam guess karke 'kaunse exist karte hain' pata na chale."""
    alice = world["alice_token"]
    foreign = client.get("/documents", headers=jwt_headers(alice, world["b"]))
    missing = client.get("/documents", headers=jwt_headers(alice, "does_not_exist_" + uuid.uuid4().hex[:6]))
    injected = client.get("/documents", headers=jwt_headers(alice, 'x" or workspace_id != "'))
    assert foreign.status_code == missing.status_code == injected.status_code == 403
    assert foreign.json() == missing.json() == injected.json()


def _forge(claims_update: dict, secret: str = JWT_SECRET, algorithm: str = "HS256") -> str:
    now = datetime.now(timezone.utc)
    claims = {"sub": "x", "iat": now, "exp": now + timedelta(minutes=5), "iss": "rag-api", "aud": "rag-api"}
    claims.update(claims_update)
    return jwt.encode(claims, secret, algorithm=algorithm)


def test_tampered_tokens_rejected(client, world):
    alice_id, ws_b = world["alice"], world["b"]
    bob_id = world["bob"]
    good = world["alice_token"]
    header, payload, sig = good.split(".")
    flipped = sig[:-2] + ("AA" if sig[-2:] != "AA" else "BB")
    cases = {
        "bad signature": f"{header}.{payload}.{flipped}",
        "wrong secret (Alice claims to be Bob)": _forge({"sub": bob_id}, secret="attacker-secret-" + "x" * 40),
        "alg none": _forge({"sub": bob_id}, secret="", algorithm="none"),
        "expired": _forge({"sub": alice_id, "iat": datetime.now(timezone.utc) - timedelta(hours=2),
                           "exp": datetime.now(timezone.utc) - timedelta(hours=1)}),
        "wrong audience": _forge({"sub": alice_id, "aud": "some-other-api"}),
        "wrong issuer": _forge({"sub": alice_id, "iss": "evil"}),
        "missing exp": jwt.encode({"sub": alice_id, "iat": int(time.time()), "iss": "rag-api",
                                   "aud": "rag-api"}, JWT_SECRET, algorithm="HS256"),
        "unknown user": _forge({"sub": "ghost_" + uuid.uuid4().hex[:6]}),
        "garbage": "not.a.jwt",
    }
    for name, token in cases.items():
        r = client.get("/documents", headers=jwt_headers(token, ws_b))
        assert r.status_code == 401, f"{name}: expected 401, got {r.status_code}"


def test_membership_revocation_is_immediate(client, world):
    """Membership token mein nahi, DB mein hai: hatate hi SAME token se access band."""
    alice, ws_b = world["alice"], world["b"]
    token = world["alice_token"]
    add_member(client, alice, ws_b)
    assert client.get("/documents", headers=jwt_headers(token, ws_b)).status_code == 200
    assert client.delete(f"/admin/workspaces/{ws_b}/members/{alice}", headers=ADMIN_H).status_code == 204
    assert client.get("/documents", headers=jwt_headers(token, ws_b)).status_code == 403


def test_disabled_user_token_stops_working(client, world):
    from app.db import get_db
    token = world["alice_token"]
    assert client.get("/me", headers=jwt_headers(token, world["a"])).status_code == 200
    get_db().set_user_disabled(world["alice"])
    assert client.get("/me", headers=jwt_headers(token, world["a"])).status_code == 401


def test_login_failures_look_identical(client, world):
    wrong_pw = client.post("/auth/token", json={"user_id": world["alice"], "password": "wrong-password"})
    no_user = client.post("/auth/token", json={"user_id": "nobody_x", "password": "wrong-password"})
    assert wrong_pw.status_code == no_user.status_code == 401
    assert wrong_pw.json() == no_user.json()


def test_admin_endpoints_need_admin_token(client, world):
    alice = jwt_headers(world["alice_token"], world["a"])
    assert client.post("/admin/users", json={"user_id": "mallory", "password": "x" * 10},
                       headers=alice).status_code == 401
    assert client.put(f"/admin/workspaces/{world['b']}/members/{world['alice']}",
                      headers=alice).status_code == 401


# ====================================================================== storage layer
@pytest.mark.parametrize("tenancy", ["partition_key", "collection_per_workspace"])
@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_vectorstore_never_returns_other_workspace(tmp_path, tenancy, mode):
    """API ke neeche bhi: same text dono workspaces mein ho tab bhi search apne hi workspace ka lautaye."""
    from app.embeddings import HashEmbedder
    from app.ingestion.chunker import Chunk
    from app.vectorstore import VectorStore

    emb = HashEmbedder(64)
    vs = VectorStore(str(tmp_path / f"iso_{tenancy}.db"), "iso", 64, embedder_id="hash:hash", tenancy=tenancy)
    docs = {}
    for ws, extra in (("ws_a", "alpha"), ("ws-b", "bravo")):     # '-' bhi: collection naam encoding test
        text = f"{SECRET_TEXT} owner {extra}"
        docs[ws] = uuid.uuid4().hex
        vs.insert_chunks(workspace_id=ws, document_id=docs[ws], filename=f"{ws}.pdf",
                         chunks=[Chunk(text=text, page=1, chunk_index=0)], vectors=emb.embed_documents([text]))

    for ws, other in (("ws_a", "ws-b"), ("ws-b", "ws_a")):
        hits = vs.search(workspace_id=ws, query_vector=emb.embed_query("zebra launch code"),
                         query_text="zebra launch code", top_k=10, mode=mode)
        assert [h.document_id for h in hits] == [docs[ws]], f"{ws} saw {other}'s data"

    # Delete/drop sirf apne workspace ko chhoote hain
    vs.delete_document(workspace_id="ws_a", document_id=docs["ws-b"])   # galat workspace: no-op
    assert vs.count("ws-b") == 1
    vs.drop_workspace("ws_a")
    assert vs.count("ws_a") == 0 and vs.count("ws-b") == 1

    with pytest.raises(ValueError):
        vs.search(workspace_id='x" or workspace_id != "', query_vector=emb.embed_query("q"),
                  query_text="q", top_k=5, mode=mode)


def test_collection_names_are_injective(tmp_path):
    """'a-b' aur 'a_1b' jaise workspaces kabhi ek collection share na karein."""
    from app.vectorstore import VectorStore
    vs = VectorStore(str(tmp_path / "names.db"), "c", 8, tenancy="collection_per_workspace")
    names = {ws: vs.collection_for(ws) for ws in ["a-b", "a_b", "a_1b", "a__b", "a_0b", "A-b"]}
    assert len(set(names.values())) == len(names)
