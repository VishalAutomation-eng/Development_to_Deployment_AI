"""Task 5: agent runs ka lifecycle. API (main.py) aur scripts/agent_demo.py dono yahi use karte hain.

    start(ws, question)          -> graph chalao jab tak approval pe na ruke   -> awaiting_approval
    decide(ws, run_id, action)   -> decision state mein likho, graph resume    -> approved / rejected /
                                                                                  stopped / (revise: phir awaiting_approval)
    get(ws, run_id)              -> checkpoint se current state

Run id = LangGraph thread_id. Checkpointer (SQLite) har superstep ke baad state save karta hai, isliye
approval ke intezaar mein server restart ho jaye to bhi run wahin se aage badhta hai.

Timeout guardrail: har segment `asyncio.wait_for` mein. Insaan ka sochne ka time count nahi hota
(graph tab chal hi nahi raha). Timeout pe graph task cancel; checkpoint pichle poore superstep pe rehta
hai; run `timed_out` mark (SQLite agent_runs), kyunki graph state mein ab kuch likh nahi sakte.
"""
import asyncio
import logging
import uuid
from functools import lru_cache
from typing import Any, Literal

from langgraph.errors import GraphRecursionError
from pydantic import BaseModel

from ..config import get_settings
from ..db import Database
from ..extraction.client import OpenAICompatibleLLM
from ..llm import resolve_provider
from ..metrics import AGENT_RUNS
from .graph import Limits, compile_graph
from .tools import SearchTool

log = logging.getLogger("rag.agent")

RunStatus = Literal["running", "awaiting_approval", "approved", "rejected", "stopped", "timed_out", "failed"]
Action = Literal["approve", "revise", "reject"]


class RunConflict(Exception):
    """Run approval ka intezaar nahi kar raha (pehle hi decide ho gaya / chal raha hai)."""


class FindingSummary(BaseModel):
    sub_question: str
    sources: int
    error: str | None = None


class Usage(BaseModel):
    tokens_used: int
    token_budget: int
    steps: int
    max_steps: int
    revision: int
    max_revisions: int


class RunView(BaseModel):
    run_id: str
    status: RunStatus
    question: str
    sub_questions: list[str] = []
    findings: list[FindingSummary] = []
    draft: str | None = None
    final_report: str | None = None
    citations: list[dict] = []
    reviews: list[dict] = []
    notes: list[str] = []
    guardrail: str | None = None
    usage: Usage
    error: str | None = None
    next_actions: list[Action] = []
    created_at: str
    updated_at: str


@lru_cache
def get_agent_llm() -> OpenAICompatibleLLM | None:
    """Task 4 wala structured client (token usage ke saath). Self-hosted server na ho -> None (offline)."""
    s = get_settings()
    if s.ollama_url and resolve_provider() == "ollama":
        return OpenAICompatibleLLM(s.ollama_url, s.ollama_model, guided=s.extraction_guided,
                                   timeout=min(120, s.agent_timeout_s))
    return None


class AgentRunner:
    def __init__(self, db: Database, checkpointer: Any, search: SearchTool, llm: Any | None,
                 limits: Limits | None = None) -> None:
        self.db, self.limits = db, limits or Limits.from_settings()
        self.graph = compile_graph(llm, search, self.limits, checkpointer)
        self._locks: dict[str, asyncio.Lock] = {}

    def _config(self, run_id: str) -> dict:
        # recursion_limit = LangGraph ka hard cap (ek invocation ke supersteps). Asli step guardrail
        # state["steps"] hai (poore run ka); ye sirf backstop agar graph mein koi bug loop bana de.
        return {"configurable": {"thread_id": run_id}, "recursion_limit": self.limits.max_steps + 5}

    # ------------------------------------------------------------------ public API
    async def start(self, workspace_id: str, question: str) -> RunView:
        run_id = uuid.uuid4().hex
        self.db.create_run(run_id, workspace_id, question)
        initial = {"workspace_id": workspace_id, "question": question, "revision": 0,
                   "tokens_used": 0, "steps": 0, "findings": [], "notes": [], "reviews": []}
        async with self._lock(run_id):
            return await self._advance(run_id, initial)

    async def decide(self, workspace_id: str, run_id: str, action: Action,
                     feedback: str | None = None) -> RunView | None:
        if not self._owned(workspace_id, run_id):
            return None
        async with self._lock(run_id):
            cfg = self._config(run_id)
            snap = await self.graph.aget_state(cfg)
            if self.db.get_run(run_id)["status"] != "awaiting_approval" or snap.next != ("approval",):
                raise RunConflict("run is not awaiting approval")
            # Decision state mein, jaise "draft" node ne likha ho -> graph next = approval hi rehta hai
            await self.graph.aupdate_state(cfg, {"decision": {"action": action, "feedback": feedback}})
            self.db.update_run(run_id, "running")
            return await self._advance(run_id, None)

    async def get(self, workspace_id: str, run_id: str) -> RunView | None:
        if not self._owned(workspace_id, run_id):
            return None
        return await self._view(run_id)

    def list(self, workspace_id: str) -> list[dict]:
        return self.db.list_runs(workspace_id)

    # ------------------------------------------------------------------ internals
    def _owned(self, workspace_id: str, run_id: str) -> bool:
        row = self.db.get_run(run_id)
        return row is not None and row["workspace_id"] == workspace_id   # doosre ka run = 404 (exist bhi na bataye)

    def _lock(self, run_id: str) -> asyncio.Lock:
        # Ek run pe ek waqt ek hi decide (double-click approve do baar resume na kare)
        return self._locks.setdefault(run_id, asyncio.Lock())

    async def _advance(self, run_id: str, inp: dict | None) -> RunView:
        cfg = self._config(run_id)
        status, error = "failed", None
        try:
            await asyncio.wait_for(self.graph.ainvoke(inp, cfg), timeout=self.limits.timeout_s)
            snap = await self.graph.aget_state(cfg)
            status = "awaiting_approval" if snap.next == ("approval",) else (snap.values.get("outcome") or "failed")
        except asyncio.TimeoutError:
            status, error = "timed_out", f"run exceeded {self.limits.timeout_s:.0f}s (timeout guardrail)"
        except GraphRecursionError:
            status, error = "stopped", "recursion limit hit (step guardrail backstop)"
        except Exception as e:
            log.exception("agent run %s failed", run_id)
            error = f"{type(e).__name__}: {e}"[:300]
        self.db.update_run(run_id, status, error)
        AGENT_RUNS.labels(status).inc()
        log.info("agent run %s -> %s", run_id, status)
        return await self._view(run_id)

    async def _view(self, run_id: str) -> RunView:
        row = self.db.get_run(run_id)
        v = (await self.graph.aget_state(self._config(run_id))).values
        L = self.limits
        return RunView(
            run_id=run_id, status=row["status"], question=row["question"],
            sub_questions=v.get("sub_questions", []),
            findings=[FindingSummary(sub_question=f["sub_question"], sources=len(f["sources"]), error=f["error"])
                      for f in sorted(v.get("findings", []), key=lambda f: f["index"])],
            draft=v.get("draft"), final_report=v.get("final_report"), citations=v.get("citations", []),
            reviews=v.get("reviews", []), notes=v.get("notes", []), guardrail=v.get("guardrail"),
            usage=Usage(tokens_used=v.get("tokens_used", 0), token_budget=L.token_budget,
                        steps=v.get("steps", 0), max_steps=L.max_steps,
                        revision=v.get("revision", 0), max_revisions=L.max_revisions),
            error=row["error"],
            next_actions=(["approve", "revise", "reject"] if v.get("revision", 0) < L.max_revisions
                          else ["approve", "reject"]) if row["status"] == "awaiting_approval" else [],
            created_at=row["created_at"], updated_at=row["updated_at"])
