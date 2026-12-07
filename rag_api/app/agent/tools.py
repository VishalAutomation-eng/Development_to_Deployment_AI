"""Task 5: agent ka search tool. Graph ko farak nahi padta search kahan se aaya:

    InProcessSearch  -> app.retrieval.retrieve() seedha (API ke andar: /agent/runs)
    MCPSearch        -> MCP client -> `rag-search` MCP server -> RAG API /search
                        (scripts/agent_demo.py --via-mcp: wahi tool jo Claude Code / koi bhi MCP
                        client use karta hai, ab hamara agent bhi usi protocol se use karta hai)

Dono ka output same shape: list of Source dicts (document_id, filename, page, chunk_index, score, text).
"""
import asyncio
import json
from typing import Any, Protocol

from ..retrieval import retrieve


class SearchTool(Protocol):
    name: str

    async def search(self, workspace_id: str, query: str, top_k: int) -> list[dict]: ...


class InProcessSearch:
    name = "in-process"

    async def search(self, workspace_id: str, query: str, top_k: int) -> list[dict]:
        # retrieve() sync hai (CPU + Milvus I/O): event loop block na ho
        sources = await asyncio.to_thread(retrieve, workspace_id, query, top_k)
        return [s.model_dump() for s in sources]


class MCPSearch:
    """Connected `mcp.Client` ke upar. Workspace MCP server ki API key se tay hota hai (server side),
    isliye yahan `workspace_id` sirf check ke liye: galat workspace ka agent doosre ka data na padhe."""
    name = "mcp"

    def __init__(self, client: Any, expected_workspace: str | None = None) -> None:
        self.client, self.expected_workspace = client, expected_workspace

    async def search(self, workspace_id: str, query: str, top_k: int) -> list[dict]:
        if self.expected_workspace and workspace_id != self.expected_workspace:
            raise PermissionError(f"MCP server is bound to workspace {self.expected_workspace!r}")
        res = await self.client.call_tool("search_documents", {"query": query, "top_k": top_k})
        if res.is_error:
            raise RuntimeError(f"MCP tool error: {_text(res)[:200]}")
        data = res.structured_content
        if data is None:                       # structured output na ho to text JSON
            data = json.loads(_text(res))
        return data["results"] if isinstance(data, dict) else data


def _text(res: Any) -> str:
    return "".join(getattr(c, "text", "") for c in res.content)
