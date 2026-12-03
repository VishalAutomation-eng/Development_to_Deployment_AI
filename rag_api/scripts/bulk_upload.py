"""Folder ki saari PDFs upload karo aur sab jobs complete hone tak status poll karo.

RAG_API_KEY=rag_... python scripts/bulk_upload.py data/sample_pdfs/engineering
"""
import argparse
import os
import sys
import time
from pathlib import Path

import httpx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--api-key", default=os.getenv("RAG_API_KEY"),
                    help="workspace API key (ya env RAG_API_KEY)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8010")
    args = ap.parse_args()
    if not args.api_key:
        sys.exit("--api-key ya RAG_API_KEY chahiye (scripts/create_api_key.py se banao)")
    headers = {"Authorization": f"Bearer {args.api_key}"}

    pdfs = sorted(args.folder.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs in {args.folder}")

    with httpx.Client(base_url=args.base_url, timeout=60, headers=headers) as client:
        job_ids = []
        t0 = time.perf_counter()
        for pdf in pdfs:
            with pdf.open("rb") as f:
                r = client.post("/upload", files={"file": (pdf.name, f, "application/pdf")})
            r.raise_for_status()
            body = r.json()
            if body["duplicate"]:
                print(f"  SKIP {pdf.name:<28} (same content pehle se indexed)")
            job_ids.append(body["job_id"])
        print(f"Uploaded {len(pdfs)} files in {time.perf_counter() - t0:.2f}s "
              f"(upload fast hai kyunki ingestion background mein hai)")

        pending = set(job_ids)
        while pending:
            time.sleep(0.5)
            for jid in list(pending):
                job = client.get(f"/jobs/{jid}").json()
                if job["status"] in ("completed", "failed"):
                    pending.discard(jid)
                    mark = "OK  " if job["status"] == "completed" else "FAIL"
                    print(f"  {mark} {job['filename']:<28} chunks={job['num_chunks']} {job['error'] or ''}")
        print(f"All jobs finished in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
