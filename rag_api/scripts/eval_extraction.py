"""Task 4: 10 invoices -> extraction -> ground truth se field-by-field accuracy.

    python scripts/generate_invoices.py                  # ek baar: PDFs + labels
    python scripts/eval_extraction.py                    # default: guided JSON + 3 attempts
    python scripts/eval_extraction.py --max-attempts 1   # retry ke bina (ablation)
    python scripts/eval_extraction.py --no-guided        # server-side JSON schema ke bina
    python scripts/eval_extraction.py --text-mode plain  # PDF layout ke bina
    python scripts/eval_extraction.py --url http://host:8100/v1/chat/completions --model <id> --max-tokens 2000

Output: per-document table + summary; poora result (raw attempts, errors, data) JSON mein
data/extraction/results/ -> manual review ke liye.
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.extraction.client import OpenAICompatibleLLM  # noqa: E402
from app.extraction.extractor import Extractor  # noqa: E402
from app.extraction.pdftext import pdf_text  # noqa: E402
from evaluation.extraction_metrics import HEADER_FIELDS, score_invoice  # noqa: E402

DOCS = ROOT / "data" / "extraction" / "invoices"
RESULTS = ROOT / "data" / "extraction" / "results"
# Sahi behaviour sirf "data sahi" nahi: inv07 ka document khud galat hai -> flag hona chahiye.
EXPECTED_STATUS = {"inv07": {"needs_review"}}
OK = {"ok", "ok_after_retry"}
VALID = OK | {"needs_review"}          # schema-valid JSON mila (data usable)


async def run(a) -> dict:
    s = get_settings()
    llm = OpenAICompatibleLLM(a.url or s.ollama_url, a.model or s.ollama_model, guided=not a.no_guided,
                              max_tokens=a.max_tokens)
    ex = Extractor(llm, max_attempts=a.max_attempts, guided=not a.no_guided)
    labels = json.loads((DOCS / "labels.json").read_text())
    names = sorted(labels)[: a.limit] if a.limit else sorted(labels)

    rows = []
    for name in names:
        text = pdf_text(DOCS / f"{name}.pdf", a.text_mode)
        t0 = time.perf_counter()
        res = await ex.extract(text, "invoice")
        secs = time.perf_counter() - t0
        sc = score_invoice(labels[name], res.data)
        expected = EXPECTED_STATUS.get(name, OK)
        rows.append({"doc": name, "status": res.status, "status_ok": res.status in expected,
                     "attempts": len(res.attempts), "seconds": secs, **sc,
                     "result": res.model_dump(mode="json")})
        print(f"  {name}: {res.status:<15} attempts={len(res.attempts)} "
              f"fields {sc['fields_correct']}/{sc['fields_total']} items {sc['items_correct']}/{sc['items_total']}"
              f"{'  wrong: ' + ', '.join(sc['wrong']) if sc['wrong'] else ''}", file=sys.stderr, flush=True)

    n = len(rows)
    summary = {
        "docs": n,
        "valid_json": sum(r["status"] in VALID for r in rows) / n,
        "field_accuracy": sum(r["fields_correct"] for r in rows) / sum(r["fields_total"] for r in rows),
        "line_item_accuracy": sum(r["items_correct"] for r in rows) / sum(r["items_total"] for r in rows),
        "docs_fully_correct": sum(r["all_correct"] for r in rows) / n,
        "status_correct": sum(r["status_ok"] for r in rows) / n,
        "retried": sum(r["attempts"] > 1 for r in rows),
        "avg_attempts": statistics.mean(r["attempts"] for r in rows),
        "latency_p50_s": statistics.median(r["seconds"] for r in rows),
        "per_field": {f: sum(r["fields"][f] for r in rows) / n for f in HEADER_FIELDS},
    }
    config = {"model": llm.name, "guided": not a.no_guided, "max_attempts": a.max_attempts,
              "text_mode": a.text_mode}
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"config": config, "summary": summary, "rows": rows}, indent=2, ensure_ascii=False))
    return {"config": config, "summary": summary, "rows": rows, "file": str(out)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--no-guided", action="store_true", help="response_format json_schema band")
    ap.add_argument("--text-mode", choices=["layout", "plain"], default="layout")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--url", help="doosra OpenAI-compatible server (default: .env ollama_url)")
    ap.add_argument("--model", help="model id (default: .env ollama_model)")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--json-summary", action="store_true")
    a = ap.parse_args()
    res = asyncio.run(run(a))
    s, rows = res["summary"], res["rows"]

    print(f"\nconfig: {res['config']}\n")
    print("| Doc | Status | Attempts | Fields | Line items | Wrong fields |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        flag = "" if r["status_ok"] else " (unexpected)"
        print(f"| {r['doc']} | {r['status']}{flag} | {r['attempts']} | {r['fields_correct']}/{r['fields_total']} | "
              f"{r['items_correct']}/{r['items_total']} | {', '.join(r['wrong']) or '-'} |")
    print(f"\nvalid JSON: {s['valid_json']:.0%} | field accuracy: {s['field_accuracy']:.1%} | "
          f"line items: {s['line_item_accuracy']:.1%} | docs fully correct: {s['docs_fully_correct']:.0%} | "
          f"status correct: {s['status_correct']:.0%} | retried: {s['retried']} | "
          f"p50 latency: {s['latency_p50_s']:.1f}s")
    print(f"results: {res['file']}")
    if a.json_summary:
        print("SUMMARY_JSON " + json.dumps({"config": res["config"], "summary": s, "file": res["file"]}))


if __name__ == "__main__":
    main()
