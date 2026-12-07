"""Task 2 — Persistent metadata store (SQLite).

Task 1 mein jobs ek Python dict mein the -> server restart = sab status gayab.
Ab teen tables ek SQLite file mein:

  workspaces   (workspace_id, name, created_at)
  api_keys     (key_hash, workspace_id, name, created_at, revoked)
  documents    (document_id, job_id, workspace_id, filename, sha256, status, stage,
                num_pages, num_chunks, error, created_at, updated_at)

Task 3 (JWT users):
  users        (user_id, password_hash, created_at, disabled)
  memberships  (user_id, workspace_id, role, created_at)   <- "kaun kis workspace ka member hai"
  Membership JWT ke andar NAHI hai: har request pe DB se check hoti hai, isliye kisi ko workspace se
  hatao to agli request se hi access band (token expire hone ka intezaar nahi).

Task 5 (research agent):
  agent_runs   (run_id, workspace_id, question, status, error, created_at, updated_at)
  Graph ka poora state LangGraph checkpointer (alag SQLite file) mein hai; ye table sirf "kis
  workspace ka run hai" (ownership) aur woh status rakhta hai jo graph state mein nahi likh sakte
  (timed_out / failed: graph beech mein ruka, checkpoint pichle step pe hai).

Ek document = ek ingestion job, isliye job ki saari fields documents row mein hi hain.
Milvus mein vectors hain, SQLite mein "kaunsa document kis haal mein hai" — dono ka kaam alag.

Production: SQLite -> Postgres (same SQL, multi-process safe). SQLite yahan theek hai kyunki
ek hi process hai; `check_same_thread=False` + lock se threads (to_thread) se bhi safe.
"""
import hashlib
import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from .config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS workspaces (
    workspace_id TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS api_keys (
    key_hash     TEXT PRIMARY KEY,
    key_prefix   TEXT NOT NULL,
    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id),
    name         TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    revoked      INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS documents (
    document_id  TEXT PRIMARY KEY,
    job_id       TEXT UNIQUE NOT NULL,
    workspace_id TEXT NOT NULL,
    filename     TEXT NOT NULL,
    sha256       TEXT NOT NULL,
    status       TEXT NOT NULL,
    stage        TEXT NOT NULL,
    num_pages    INTEGER,
    num_chunks   INTEGER,
    error        TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_docs_ws     ON documents(workspace_id, created_at);
CREATE INDEX IF NOT EXISTS idx_docs_status ON documents(status);
CREATE INDEX IF NOT EXISTS idx_docs_hash   ON documents(workspace_id, sha256);
CREATE TABLE IF NOT EXISTS users (
    user_id       TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    disabled      INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS memberships (
    user_id      TEXT NOT NULL REFERENCES users(user_id),
    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id),
    role         TEXT NOT NULL DEFAULT 'member',
    created_at   TEXT NOT NULL,
    PRIMARY KEY (user_id, workspace_id)
);
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id       TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    question     TEXT NOT NULL,
    status       TEXT NOT NULL,
    error        TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_ws ON agent_runs(workspace_id, created_at);
"""

DOC_FIELDS = {"status", "stage", "num_pages", "num_chunks", "error"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_key(raw_key: str) -> str:
    # API key DB mein plain text NAHI — sirf SHA-256. DB leak ho to bhi keys safe.
    # (Random 32-byte keys ke liye plain SHA-256 kaafi hai; passwords ke liye bcrypt/argon2 chahiye.)
    return hashlib.sha256(raw_key.encode()).hexdigest()


def hash_password(password: str) -> str:
    """Passwords chhote/guessable hote hain, isliye SHA-256 nahi: scrypt (slow + memory-hard, stdlib).
    Format: scrypt$<salt hex>$<hash hex>. Har user ka random salt -> same password, alag hash."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, salt_hex, hash_hex = stored.split("$")
    except ValueError:
        return False
    if algo != "scrypt":
        return False
    digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), n=2**14, r=8, p=1, dklen=32)
    return secrets.compare_digest(digest.hex(), hash_hex)


# Timing attack se bachav: user exist na kare tab bhi ek hash compute karo (dono cases same time)
_DUMMY_HASH = hash_password("dummy-password-for-timing")


class Database:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")  # readers writers ko block nahi karte
        self.conn.executescript(SCHEMA)
        self._lock = threading.Lock()

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def _all(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def _one(self, sql: str, params: tuple = ()) -> dict | None:
        rows = self._all(sql, params)
        return rows[0] if rows else None

    # ------------------------------------------------------------ workspaces / keys
    def ensure_workspace(self, workspace_id: str, name: str | None = None) -> None:
        self._exec("INSERT OR IGNORE INTO workspaces VALUES (?, ?, ?)",
                   (workspace_id, name or workspace_id, now_iso()))

    def create_api_key(self, workspace_id: str, name: str = "default") -> str:
        """Naya key banao. Raw key SIRF yahin ek baar return hota hai — dobara nahi dikh sakta."""
        self.ensure_workspace(workspace_id)
        raw = "rag_" + secrets.token_urlsafe(32)
        self._exec("INSERT INTO api_keys VALUES (?, ?, ?, ?, ?, 0)",
                   (hash_key(raw), raw[:10], workspace_id, name, now_iso()))
        return raw

    def workspace_for_key(self, raw_key: str) -> str | None:
        row = self._one("SELECT workspace_id FROM api_keys WHERE key_hash = ? AND revoked = 0",
                        (hash_key(raw_key),))
        return row["workspace_id"] if row else None

    def revoke_api_key(self, raw_key: str) -> bool:
        return self._exec("UPDATE api_keys SET revoked = 1 WHERE key_hash = ?",
                          (hash_key(raw_key),)).rowcount > 0

    # ------------------------------------------------------------ users / memberships (Task 3)
    def create_user(self, user_id: str, password: str) -> bool:
        """False agar user pehle se hai."""
        cur = self._exec("INSERT OR IGNORE INTO users VALUES (?, ?, ?, 0)",
                         (user_id, hash_password(password), now_iso()))
        return cur.rowcount > 0

    def authenticate(self, user_id: str, password: str) -> bool:
        row = self._one("SELECT password_hash, disabled FROM users WHERE user_id = ?", (user_id,))
        ok = verify_password(password, row["password_hash"] if row else _DUMMY_HASH)
        return bool(row) and ok and not row["disabled"]

    def user_active(self, user_id: str) -> bool:
        row = self._one("SELECT disabled FROM users WHERE user_id = ?", (user_id,))
        return bool(row) and not row["disabled"]

    def set_user_disabled(self, user_id: str, disabled: bool = True) -> None:
        self._exec("UPDATE users SET disabled = ? WHERE user_id = ?", (int(disabled), user_id))

    def add_member(self, user_id: str, workspace_id: str, role: str = "member") -> None:
        self.ensure_workspace(workspace_id)
        self._exec("INSERT OR REPLACE INTO memberships VALUES (?, ?, ?, ?)",
                   (user_id, workspace_id, role, now_iso()))

    def remove_member(self, user_id: str, workspace_id: str) -> bool:
        return self._exec("DELETE FROM memberships WHERE user_id = ? AND workspace_id = ?",
                          (user_id, workspace_id)).rowcount > 0

    def is_member(self, user_id: str, workspace_id: str) -> bool:
        return self._one("SELECT 1 FROM memberships WHERE user_id = ? AND workspace_id = ?",
                         (user_id, workspace_id)) is not None

    def workspaces_for_user(self, user_id: str) -> list[str]:
        return [r["workspace_id"] for r in self._all(
            "SELECT workspace_id FROM memberships WHERE user_id = ? ORDER BY workspace_id", (user_id,))]

    # ------------------------------------------------------------ documents (= jobs)
    def create_document(self, *, document_id: str, job_id: str, workspace_id: str,
                        filename: str, sha256: str) -> dict:
        ts = now_iso()
        self._exec(
            "INSERT INTO documents (document_id, job_id, workspace_id, filename, sha256,"
            " status, stage, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 'queued', 'queued', ?, ?)",
            (document_id, job_id, workspace_id, filename, sha256, ts, ts))
        return self.get_document(document_id)

    def update_document(self, document_id: str, **changes) -> None:
        bad = set(changes) - DOC_FIELDS
        if bad:  # column names SQL mein jaate hain — whitelist zaroori
            raise ValueError(f"unknown fields: {bad}")
        cols = ", ".join(f"{k} = ?" for k in changes)
        self._exec(f"UPDATE documents SET {cols}, updated_at = ? WHERE document_id = ?",
                   (*changes.values(), now_iso(), document_id))

    def get_document(self, document_id: str) -> dict | None:
        return self._one("SELECT * FROM documents WHERE document_id = ?", (document_id,))

    def get_by_job(self, job_id: str) -> dict | None:
        return self._one("SELECT * FROM documents WHERE job_id = ?", (job_id,))

    def find_duplicate(self, workspace_id: str, sha256: str) -> dict | None:
        """Same workspace mein same file (content hash) pehle se hai aur fail nahi hui?"""
        return self._one(
            "SELECT * FROM documents WHERE workspace_id = ? AND sha256 = ? AND status != 'failed'"
            " ORDER BY created_at LIMIT 1", (workspace_id, sha256))

    def list_documents(self, workspace_id: str, status: str | None = None,
                       limit: int = 100, offset: int = 0) -> list[dict]:
        sql, params = "SELECT * FROM documents WHERE workspace_id = ?", [workspace_id]
        if status:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        return self._all(sql, (*params, limit, offset))

    def delete_document(self, document_id: str) -> None:
        self._exec("DELETE FROM documents WHERE document_id = ?", (document_id,))

    def completed_documents(self) -> list[dict]:
        """Task 3 migration: naye index mein jo documents nahi hain unhe re-index karna hai."""
        return self._all("SELECT * FROM documents WHERE status = 'completed' ORDER BY created_at")

    def requeue_document(self, document_id: str) -> None:
        self.update_document(document_id, status="queued", stage="queued", error=None)

    def unfinished_documents(self) -> list[dict]:
        """Restart recovery: jo jobs 'queued' ya 'processing' mein reh gayi thi."""
        return self._all("SELECT * FROM documents WHERE status IN ('queued', 'processing')"
                         " ORDER BY created_at")

    # ------------------------------------------------------------ agent runs (Task 5)
    def create_run(self, run_id: str, workspace_id: str, question: str) -> None:
        ts = now_iso()
        self._exec("INSERT INTO agent_runs VALUES (?, ?, ?, 'running', NULL, ?, ?)",
                   (run_id, workspace_id, question, ts, ts))

    def update_run(self, run_id: str, status: str, error: str | None = None) -> None:
        self._exec("UPDATE agent_runs SET status = ?, error = ?, updated_at = ? WHERE run_id = ?",
                   (status, error, now_iso(), run_id))

    def get_run(self, run_id: str) -> dict | None:
        return self._one("SELECT * FROM agent_runs WHERE run_id = ?", (run_id,))

    def list_runs(self, workspace_id: str, limit: int = 50) -> list[dict]:
        return self._all("SELECT * FROM agent_runs WHERE workspace_id = ? ORDER BY created_at DESC LIMIT ?",
                         (workspace_id, limit))


@lru_cache
def get_db() -> Database:
    return Database(get_settings().sqlite_path)
