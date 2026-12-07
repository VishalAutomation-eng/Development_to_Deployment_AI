"""Task 5 demo: multi-part sawaal -> LangGraph agent -> approval pause -> final report.
Agent ka search MCP ke through jaata hai (agent = MCP client, `rag-search` = MCP server).

    RAG_API_KEY=rag_... python scripts/agent_demo.py "Q1, Q2 and Q3?"                 # terminal mein approve
    RAG_API_KEY=rag_... python scripts/agent_demo.py "..." --decide "revise:Add a summary table" approve
    ... --token-budget 3000      # guardrail dekhna: draft extractive ho jaata hai
    ... --timeout 5              # guardrail dekhna: timed_out

LLM = .env ka self-hosted server (ollama_url / ollama_model), wahi jo /chat aur extraction use karte hain.

    agent_demo.py ─ LangGraph ─ retrieve node ─ MCPSearch ─stdio─> app.mcp_server ─HTTP─> RAG API /search
"""
import argparse
import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from mcp import Client  # noqa: E402

from app.agent import AgentRunner, Limits, MCPSearch, RunView  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.extraction.client import OpenAICompatibleLLM  # noqa: E402
from scripts.mcp_client_demo import server_params  # noqa: E402


def show(v: RunView, t: float) -> None:
    u = v.usage
    print(f"\n=== status: {v.status}  ({t:.1f}s)  tokens {u.tokens_used}/{u.token_budget}  "
          f"steps {u.steps}/{u.max_steps}  revision {u.revision}/{u.max_revisions}"
          f"{'  GUARDRAIL: ' + v.guardrail if v.guardrail else ''}")
    if v.error:
        print(f"error: {v.error}")
    for n in v.notes:
        print(f"note: {n}")
    if v.status == "awaiting_approval" or v.final_report:
        print("\n" + (v.final_report or v.draft or ""))


async def main(a) -> None:
    s = get_settings()
    me = httpx.get(f"{os.getenv('RAG_API_URL', 'http://localhost:8088')}/me",
                   headers={"Authorization": f"Bearer {os.environ['RAG_API_KEY']}"}, timeout=10)
    me.raise_for_status()
    ws = me.json()["workspace_id"]
    llm = OpenAICompatibleLLM(s.ollama_url, s.ollama_model, timeout=120) if s.ollama_url else None
    limits = Limits(max_sub_questions=s.agent_max_sub_questions, top_k=s.agent_top_k,
                    max_steps=s.agent_max_steps, max_revisions=s.agent_max_revisions,
                    token_budget=a.token_budget or s.agent_token_budget, timeout_s=a.timeout or s.agent_timeout_s)

    async with Client(server_params()) as mcp:
        print(f"MCP connected: tools = {[t.name for t in (await mcp.list_tools()).tools]}  workspace = {ws}")
        print(f"LLM: {llm.name if llm else 'none (extractive)'}\nQuestion: {a.question}")
        db = Database(str(Path(tempfile.mkdtemp()) / "runs.db"))
        runner = AgentRunner(db, InMemorySaver(), MCPSearch(mcp, ws), llm, limits)

        t0 = time.perf_counter()
        v = await runner.start(ws, a.question)
        print("\nPlan (sub-questions):")
        for f in v.findings:
            print(f"  - {f.sub_question}   -> {f.sources} sources{'  ERROR ' + f.error if f.error else ''}")
        show(v, time.perf_counter() - t0)

        decisions = list(a.decide)
        while v.status == "awaiting_approval":
            print(f"\n>>> PAUSED for human approval. Allowed: {v.next_actions}")
            raw = decisions.pop(0) if decisions else input("decision (approve | revise:<feedback> | reject): ").strip()
            print(f">>> decision: {raw}")
            action, _, feedback = raw.partition(":")
            t0 = time.perf_counter()
            v = await runner.decide(ws, v.run_id, action.strip(), feedback.strip() or None)
            show(v, time.perf_counter() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--decide", nargs="*", default=[], help='scripted decisions: approve | reject | "revise:<text>"')
    ap.add_argument("--token-budget", type=int)
    ap.add_argument("--timeout", type=float)
    asyncio.run(main(ap.parse_args()))
