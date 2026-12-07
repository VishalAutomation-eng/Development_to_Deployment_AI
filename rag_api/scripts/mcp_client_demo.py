"""Task 5: MCP client demo. `rag-search` MCP server ko subprocess (stdio) ki tarah chalata hai, jaise
Claude Code / Claude Desktop chalate hain, aur uske tools use karta hai.

    RAG_API_KEY=rag_... python scripts/mcp_client_demo.py "how does hybrid search work"
    RAG_API_URL=http://localhost:8088 (default: deployed Nginx)

Flow:  this script (MCP client) --stdio JSON-RPC--> python -m app.mcp_server --HTTP--> RAG API /search
"""
import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcp import Client, StdioServerParameters  # noqa: E402


def server_params() -> StdioServerParameters:
    key = os.getenv("RAG_API_KEY")
    if not key:
        sys.exit("RAG_API_KEY set karo (workspace API key, rag_...)")
    return StdioServerParameters(
        command=sys.executable, args=["-m", "app.mcp_server"], cwd=str(ROOT),
        env={"RAG_API_URL": os.getenv("RAG_API_URL", "http://localhost:8088"), "RAG_API_KEY": key,
             "PATH": os.environ.get("PATH", "")})


async def main(query: str, top_k: int) -> None:
    async with Client(server_params()) as mcp:
        tools = (await mcp.list_tools()).tools
        print("MCP server tools:")
        for t in tools:
            print(f"  - {t.name}: {(t.description or '').splitlines()[0]}")
            print(f"      input schema: {list(t.input_schema.get('properties', {}))}")

        docs = await mcp.call_tool("list_documents", {})
        names = [d["filename"] for d in docs.structured_content["documents"]]
        print(f"\nlist_documents -> {len(names)} documents: {', '.join(names[:8])}{' ...' if len(names) > 8 else ''}")

        res = await mcp.call_tool("search_documents", {"query": query, "top_k": top_k})
        if res.is_error:
            sys.exit(f"tool error: {res.content[0].text}")
        print(f"\nsearch_documents(query={query!r}, top_k={top_k}):")
        for i, h in enumerate(res.structured_content["results"], 1):
            text = " ".join(h["text"].split())[:140]
            print(f"  [{i}] {h['filename']} p.{h['page']} score={h['score']:.3f}  {text}...")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--top-k", type=int, default=3)
    a = ap.parse_args()
    asyncio.run(main(a.query, a.top_k))
