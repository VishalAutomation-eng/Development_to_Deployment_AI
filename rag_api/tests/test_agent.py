"""Task 5: LangGraph agent (fake LLM + fake search, offline), guardrails, API, MCP server/client."""
import asyncio
import json

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from mcp import Client

from app.agent import AgentRunner, Limits, MCPSearch, RunConflict
from app.agent.graph import estimate_tokens
from app.db import Database
from app.extraction.client import Reply
from app.mcp_server import RagApiBackend, build_server
from tests.helpers import make_pdf, new_key, upload, wait_job, ws_name

Q = "What is the refund window, how long does shipping take, and who handles warranty claims?"
SUBS = ["What is the refund window?", "How long does shipping take?", "Who handles warranty claims?"]


def src(doc, i, text):
    return {"document_id": doc, "filename": f"{doc}.pdf", "page": i + 1, "chunk_index": i, "score": 0.9, "text": text}


CORPUS = {
    "refund": [src("policy", 0, "Refunds are accepted within 30 days.")],
    "shipping": [src("policy", 1, "Shipping takes 5-7 business days."), src("faq", 0, "Express: 2 days.")],
    "warranty": [src("warranty", 0, "Warranty claims are handled by Acme Service.")],
}


class FakeSearch:
    name = "fake"

    def __init__(self, fail_on: str | None = None):
        self.calls, self.fail_on = [], fail_on

    async def search(self, workspace_id, query, top_k):
        self.calls.append((workspace_id, query, top_k))
        if self.fail_on and self.fail_on in query.lower():
            raise ConnectionError("milvus down")
        return [s for k, v in CORPUS.items() if k in query.lower() for s in v][:top_k]


def good(v):
    """Sahi format wala draft: summary + har sub-question ka '## ' section + valid [n]."""
    return f"Summary v{v} [1].\n\n## Refund\n30 days [1].\n\n## Shipping\n5-7 days [2].\n\n## Warranty\nAcme [4]."


class FakeLLM:
    """schema diya = planner call, warna draft call. tokens har call pe."""
    name = "fake"

    def __init__(self, plan=None, drafts=(good(1), good(2), good(3)), tokens=500,
                 delay=0.0, plan_raw=None):
        self.plan, self.plan_raw = plan if plan is not None else SUBS, plan_raw
        self.drafts, self.tokens, self.delay, self.calls = list(drafts), tokens, delay, []

    async def chat(self, messages, schema=None, effort="low", max_tokens=None):
        self.calls.append({"kind": "plan" if schema else "draft", "messages": messages, "max_tokens": max_tokens})
        await asyncio.sleep(self.delay)
        if schema:
            return Reply(self.plan_raw or json.dumps({"sub_questions": self.plan}), self.tokens)
        return Reply(self.drafts.pop(0), self.tokens)


def make(tmp_path, llm=None, search=None, checkpointer=None, **limits):
    db = Database(str(tmp_path / "meta.db"))
    lim = Limits(**{"max_sub_questions": 4, "top_k": 4, "max_steps": 20, "max_revisions": 2,
                    "token_budget": 40_000, "timeout_s": 10, **limits})
    return AgentRunner(db, checkpointer or InMemorySaver(), search or FakeSearch(), llm, lim)


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ full graph + approval pause
def test_multi_part_question_runs_whole_graph_and_pauses_for_approval(tmp_path):
    llm, search = FakeLLM(), FakeSearch()
    r = make(tmp_path, llm, search)
    v = run(r.start("ws1", Q))
    assert v.status == "awaiting_approval" and v.next_actions == ["approve", "revise", "reject"]
    assert v.sub_questions == SUBS
    assert sorted(c[1] for c in search.calls) == sorted(SUBS)              # har sub-question ka retrieve
    assert all(c[0] == "ws1" and c[2] == 4 for c in search.calls)          # workspace + top_k guardrail
    assert [f.sources for f in v.findings] == [1, 2, 1]
    assert v.draft == good(1) and v.final_report is None and v.notes == []   # final abhi nahi bana
    prompt = llm.calls[1]["messages"][1]["content"]
    assert all(f"Sub-question {i}: {q}" in prompt for i, q in enumerate(SUBS, 1))
    assert '<source id="4" file="warranty.pdf"' in prompt                  # global numbering
    assert [c["n"] for c in v.citations] == [1, 2, 3, 4]
    assert v.usage.tokens_used == 1000 and v.usage.steps == 5               # plan + 3 retrieve + draft

    done = run(r.decide("ws1", v.run_id, "approve"))
    assert done.status == "approved" and done.next_actions == []
    assert done.final_report.startswith(good(1))                            # jo approve hua wahi final
    assert "[4] warranty.pdf, page 1" in done.final_report
    assert "[3] faq.pdf" not in done.final_report                           # retrieve hua, cite nahi = list mein nahi
    assert len(llm.calls) == 2                                              # approve pe koi LLM call nahi
    assert done.reviews == [{"action": "approve", "feedback": None, "revision": 0}]


def test_revise_sends_feedback_and_pauses_again(tmp_path):
    llm = FakeLLM()
    r = make(tmp_path, llm)
    v = run(r.start("ws1", Q))
    v2 = run(r.decide("ws1", v.run_id, "revise", "Add a one-line summary table"))
    assert v2.status == "awaiting_approval" and v2.draft == good(2) and v2.usage.revision == 1
    prompt = llm.calls[-1]["messages"][1]["content"]
    assert "Add a one-line summary table" in prompt and "<previous_draft>\nSummary v1" in prompt
    assert run(r.decide("ws1", v.run_id, "approve")).final_report.startswith(good(2))


def test_reject_ends_without_final_report(tmp_path):
    r = make(tmp_path, FakeLLM())
    v = run(r.start("ws1", Q))
    done = run(r.decide("ws1", v.run_id, "reject", "wrong sources"))
    assert done.status == "rejected" and done.final_report is None


def test_decide_twice_conflicts_and_other_workspace_is_not_found(tmp_path):
    r = make(tmp_path, FakeLLM())
    v = run(r.start("ws1", Q))
    assert run(r.decide("ws2", v.run_id, "approve")) is None                 # doosre workspace ka
    assert run(r.get("ws2", v.run_id)) is None
    run(r.decide("ws1", v.run_id, "approve"))
    with pytest.raises(RunConflict):
        run(r.decide("ws1", v.run_id, "approve"))


# ------------------------------------------------------------------ guardrails
def test_max_revisions_guardrail(tmp_path):
    r = make(tmp_path, FakeLLM(), max_revisions=1)
    v = run(r.start("ws1", Q))
    v = run(r.decide("ws1", v.run_id, "revise", "shorter"))
    assert v.status == "awaiting_approval" and v.next_actions == ["approve", "reject"]
    v = run(r.decide("ws1", v.run_id, "revise", "again"))
    assert v.status == "stopped" and v.guardrail == "max_revisions" and v.final_report is None


def test_max_steps_guardrail_stops_revise_loop(tmp_path):
    # plan + 3 retrieve + draft = 5; approval(6) + draft(7) = 7 <= 7 -> ek revise; doosra nahi
    r = make(tmp_path, FakeLLM(), max_steps=8, max_revisions=5)
    v = run(r.start("ws1", Q))
    v = run(r.decide("ws1", v.run_id, "revise", "x"))
    assert v.status == "awaiting_approval"
    v = run(r.decide("ws1", v.run_id, "revise", "y"))
    assert v.status == "stopped" and v.guardrail == "max_steps"


def test_token_budget_guardrail_degrades_to_extractive_draft(tmp_path):
    llm = FakeLLM(tokens=1200)
    r = make(tmp_path, llm, token_budget=1800)          # plan ke baad 600 bacha - draft prompt < 500
    v = run(r.start("ws1", Q))
    assert v.status == "awaiting_approval" and v.guardrail == "token_budget"
    assert [c["kind"] for c in llm.calls] == ["plan"]                        # draft LLM call hua hi nahi
    plan_prompt = estimate_tokens(llm.calls[0]["messages"])
    assert llm.calls[0]["max_tokens"] == 1800 - plan_prompt                  # output = budget - prompt
    assert v.draft.startswith("_(Extractive draft") and "[1]" in v.draft
    assert any("token budget" in n for n in v.notes)


def test_timeout_guardrail(tmp_path):
    r = make(tmp_path, FakeLLM(delay=1.0), timeout_s=0.2)
    v = run(r.start("ws1", Q))
    assert v.status == "timed_out" and "timeout" in v.error
    with pytest.raises(RunConflict):                                         # timed_out run approve nahi
        run(r.decide("ws1", v.run_id, "approve"))


def test_planner_caps_sub_questions_and_falls_back_on_bad_output(tmp_path):
    many = [f"refund question {i}" for i in range(6)]
    v = run(make(tmp_path, FakeLLM(plan=many), max_sub_questions=3).start("ws1", Q))
    assert len(v.sub_questions) == 3 and any("capped at 3" in n for n in v.notes)
    v = run(make(tmp_path / "b", FakeLLM(plan_raw="not json at all")).start("ws1", Q))
    assert v.sub_questions == [Q] and any("planner: invalid output" in n for n in v.notes)


def test_draft_format_check_retries_once_with_errors(tmp_path):
    """Live demo mein gpt-oss ne sections chhod diye aur 【5†L1-L3】 jaise citations diye."""
    bad = "Everything in one paragraph 【5†L1-L3】 and also [9]."
    llm = FakeLLM(drafts=[bad, good(1)])
    v = run(make(tmp_path, llm).start("ws1", Q))
    assert v.draft == good(1) and v.notes == ["draft: format check failed, fixed by 1 retry"]
    feedback = llm.calls[-1]["messages"][-1]["content"]
    assert "citations [5, 9] do not exist" in feedback and "found 0" in feedback
    assert llm.calls[-1]["messages"][-2] == {"role": "assistant", "content": bad}
    assert v.usage.tokens_used == 1500                                      # plan + draft + retry


def test_draft_still_bad_after_retry_goes_to_human_with_note(tmp_path):
    llm = FakeLLM(drafts=["no format 【2†L1】", "still no sections [2]"])
    v = run(make(tmp_path, llm).start("ws1", Q))
    assert v.status == "awaiting_approval" and v.draft == "no format [2]"   # normalised, insaan decide kare
    assert "after 1 retry" in v.notes[0] and "found 0" in v.notes[0]


def test_one_failed_search_does_not_kill_the_run(tmp_path):
    llm = FakeLLM()
    v = run(make(tmp_path, llm, FakeSearch(fail_on="shipping")).start("ws1", Q))
    assert v.status == "awaiting_approval"
    assert [f.error is not None for f in v.findings] == [False, True, False]
    assert "(search failed: ConnectionError: milvus down)" in llm.calls[1]["messages"][1]["content"]


def test_no_llm_still_runs_with_extractive_draft(tmp_path):
    v = run(make(tmp_path, None).start("ws1", "refund and shipping"))
    assert v.status == "awaiting_approval" and v.sub_questions == ["refund and shipping"]
    assert "Refunds are accepted within 30 days." in v.draft


def test_paused_run_survives_restart(tmp_path):
    """Checkpointer SQLite: naya process / naya runner, wahi run approve ho jaata hai."""
    path = str(tmp_path / "ckpt.db")

    async def first():
        async with AsyncSqliteSaver.from_conn_string(path) as cp:
            return await make(tmp_path, FakeLLM(), checkpointer=cp).start("ws1", Q)

    async def after_restart(run_id):
        async with AsyncSqliteSaver.from_conn_string(path) as cp:
            return await make(tmp_path, FakeLLM(), checkpointer=cp).decide("ws1", run_id, "approve")

    v = asyncio.run(first())
    done = asyncio.run(after_restart(v.run_id))
    assert done.status == "approved" and done.final_report.startswith(good(1))


# ------------------------------------------------------------------ API + MCP (real retrieval, offline)
@pytest.fixture
def indexed(client, tmp_path):
    auth = new_key(client, ws_name())
    res = upload(client, auth, make_pdf(tmp_path / "policy.pdf",
                                        "Refund policy: customers may return items within 30 days for a full refund."))
    wait_job(client, auth, res["job_id"])
    return auth


def test_search_endpoint(client, indexed):
    r = client.post("/search", headers=indexed, json={"query": "refund within how many days", "top_k": 3})
    assert r.status_code == 200
    assert r.json()["results"][0]["filename"] == "policy.pdf"
    assert client.post("/search", json={"query": "x"}).status_code == 401


def test_agent_api_flow(client, indexed):
    r = client.post("/agent/runs", headers=indexed, json={"question": "What is the refund policy?"})
    assert r.status_code == 201, r.text
    v = r.json()
    assert v["status"] == "awaiting_approval" and "30 days" in v["draft"]      # offline: extractive draft
    run_id = v["run_id"]
    other = new_key(client, ws_name())
    assert client.get(f"/agent/runs/{run_id}", headers=other).status_code == 404
    assert client.post(f"/agent/runs/{run_id}/decision", headers=other, json={"action": "approve"}).status_code == 404
    assert client.post(f"/agent/runs/{run_id}/decision", headers=indexed, json={"action": "ship"}).status_code == 422
    done = client.post(f"/agent/runs/{run_id}/decision", headers=indexed, json={"action": "approve"})
    assert done.status_code == 200 and done.json()["status"] == "approved"
    assert "## Sources" in done.json()["final_report"]
    assert client.post(f"/agent/runs/{run_id}/decision", headers=indexed, json={"action": "approve"}).status_code == 409
    assert client.get("/agent/runs", headers=indexed).json()[0]["status"] == "approved"
    assert client.get("/agent/runs/not-a-run-id", headers=indexed).status_code == 422
    assert 'rag_agent_runs_total{status="approved"}' in client.get("/metrics").text


def _mcp_server(client, auth):
    """Asli MCP server -> asli RAG API (ASGI, network ke bina) -> asli retrieval."""
    key = auth["Authorization"].removeprefix("Bearer ")
    backend = RagApiBackend("http://rag", key, transport=httpx.ASGITransport(app=client.app))
    return build_server(backend)


def test_mcp_server_exposes_search_tool(client, indexed):
    async def go():
        async with Client(_mcp_server(client, indexed)) as mcp:
            names = [t.name for t in (await mcp.list_tools()).tools]
            res = await mcp.call_tool("search_documents", {"query": "refund days", "top_k": 2})
            docs = await mcp.call_tool("list_documents", {})
            return names, res, docs

    names, res, docs = asyncio.run(go())
    assert names == ["search_documents", "list_documents"]
    assert not res.is_error and res.structured_content["results"][0]["filename"] == "policy.pdf"
    assert docs.structured_content["documents"][0]["filename"] == "policy.pdf"


def test_mcp_server_with_bad_key_returns_tool_error(client):
    async def go():
        async with Client(build_server(RagApiBackend("http://rag", "rag_wrong",
                                                     transport=httpx.ASGITransport(app=client.app)))) as mcp:
            return await mcp.call_tool("search_documents", {"query": "x"})

    res = asyncio.run(go())
    assert res.is_error and "401" in res.content[0].text


def test_agent_uses_search_through_mcp_client(client, indexed, tmp_path):
    """Agent ka retrieve node MCP client se tool bulata hai (wahi jo Claude Code bulayega)."""
    async def go():
        async with Client(_mcp_server(client, indexed)) as mcp:
            llm = FakeLLM(plan=["What is the refund window?"], drafts=["Summary [1].\n\n## Refund\n30 days [1]."])
            r = make(tmp_path, llm, MCPSearch(mcp, "ws1"))
            v = await r.start("ws1", "refund window?")
            wrong = await make(tmp_path / "b", None, MCPSearch(mcp, "ws1")).start("ws2", "refund?")
            return v, wrong

    v, wrong = asyncio.run(go())
    assert v.status == "awaiting_approval" and v.findings[0].sources >= 1
    assert v.citations[0]["filename"] == "policy.pdf"
    assert "PermissionError" in wrong.findings[0].error              # MCP server doosre workspace ka nahi
