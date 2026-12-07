"""Task 6 reference row: hamara production model (self-hosted gpt-oss:120b, Task 4 prompt + guided JSON),
SAME test set aur SAME scoring, single attempt. Chhote fine-tuned model ko kis'se compare kar rahe hain.

    python finetune/reference_gptoss.py                    # .env ka ollama_url / ollama_model
    python finetune/reference_gptoss.py --no-guided        # bina server-side JSON schema
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, load, messages, score, summarize  # noqa: E402

sys.path.insert(0, str(ROOT))
from app.config import get_settings  # noqa: E402
from app.extraction.client import OpenAICompatibleLLM  # noqa: E402
from app.extraction.schemas import Invoice  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


async def main(a) -> None:
    s = get_settings()
    llm = OpenAICompatibleLLM(s.ollama_url, s.ollama_model, guided=not a.no_guided)
    schema = Invoice.model_json_schema()
    report = {"name": a.name, "model": s.ollama_model, "prompt_mode": "base",
              "guided_json": not a.no_guided, "splits": {}}
    sem = asyncio.Semaphore(4)

    async def one(row):
        async with sem:
            t0 = time.perf_counter()
            reply = await llm.chat(messages(row["text"], "base"), schema=schema, effort="low")
            res = score(row, reply.text)
            res.update(output_tokens=None, seconds=time.perf_counter() - t0, truncated=False)
            return res

    for split in ("test_real", "test_synth"):
        rows = load(split)
        t0 = time.perf_counter()
        results = await asyncio.gather(*(one(r) for r in rows))
        summary = summarize(results)
        summary.update(seconds_total=round(time.perf_counter() - t0, 1),
                       seconds_per_doc=round(sum(r["seconds"] for r in results) / len(rows), 2))
        report["splits"][split] = {"summary": summary, "results": results}
        print(f"{a.name} {split}: valid JSON {summary['valid_json']:.0%}, fields {summary['field_accuracy']:.1%}, "
              f"items {summary['line_item_accuracy']:.1%}, docs fully correct {summary['docs_fully_correct']:.0%}, "
              f"{summary['seconds_per_doc']}s/doc (sequential latency)", flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{a.name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gpt-oss-120b")
    ap.add_argument("--no-guided", action="store_true")
    asyncio.run(main(ap.parse_args()))
