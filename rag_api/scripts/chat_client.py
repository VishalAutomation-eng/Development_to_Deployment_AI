"""Terminal SSE client — answer tokens aate hi print karta hai.

RAG_API_KEY=rag_... python scripts/chat_client.py "How many days of annual leave do I get?"
"""
import argparse
import os
import json
import sys

import httpx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--api-key", default=os.getenv("RAG_API_KEY"),
                    help="workspace API key (ya env RAG_API_KEY)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8010")
    args = ap.parse_args()
    if not args.api_key:
        sys.exit("--api-key ya RAG_API_KEY chahiye (scripts/create_api_key.py se banao)")
    headers = {"Authorization": f"Bearer {args.api_key}"}

    body = {"question": args.question}
    with httpx.stream("POST", f"{args.base_url}/chat", json=body, headers=headers, timeout=None) as r:
        r.raise_for_status()
        event = None
        for line in r.iter_lines():          # SSE parsing: event:/data:/blank line
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
                if event == "sources":
                    print("Sources:")
                    for i, s in enumerate(data, 1):
                        print(f"  [{i}] {s['filename']} p.{s['page']} (score {s['score']})")
                    print("\nAnswer:")
                elif event == "token":
                    print(data["text"], end="", flush=True)
                elif event == "error":
                    print(f"\n[error] {data['message']}")
                elif event == "done":
                    print(f"\n\n[done: {data['finish_reason']}]")


if __name__ == "__main__":
    main()
