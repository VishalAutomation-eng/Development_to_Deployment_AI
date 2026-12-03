"""Task 2 — RAG evaluation harness. Ek command, ek score table.

    python eval.py                       # retrieval + answer metrics (LLM configured ho to)
    python eval.py --retrieval-only      # sirf hit@5 / MRR — free, ~10s
    python eval.py --limit 10            # pehle 10 sawaal (judge ka kharcha kam)
    python eval.py --chunk-size 500 --chunk-overlap 50     # experiment: config badlo, score compare karo
    python eval.py --embedding-provider fastembed          # dusre embedding model se compare
    python eval.py --embedding-provider hash               # dumb baseline se compare
    python eval.py --judge-provider claude                 # alag judge (self-judging bias se bachne ko)

  Task 3 (retrieval experiments):
    python eval.py --retrieval-mode dense --reranker none --retrieval-only   # Task 2 baseline
    python eval.py --retrieval-mode hybrid --reranker fastembed             # hybrid + re-rank
    python eval.py --tenancy collection_per_workspace --retrieval-only      # tenancy strategy compare
    python scripts/eval_compare.py                                          # poori before/after table

Kya hota hai:
  1. Golden set load + validate (har evidence sach mein us PDF mein hai?)
  2. Fresh eval index: data/sample_pdfs/<workspace>/*.pdf -> SAME pipeline (parse/chunk/embed)
     jo API use karti hai -> alag Milvus Lite file (production data ko chhoota nahi)
  3. Har sawaal: retrieve top-k (SAME vectorstore.search, workspace filter ke saath)
     -> hit@k, reciprocal rank
  4. (optional) LLM se answer generate (SAME llm.py: gpt-oss / Claude) -> LLM judge ->
     faithfulness + answer relevance
  5. Table print + results JSON save (data/eval/results/) taaki runs compare ho sakein
"""
import argparse
import asyncio
import json
import os
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVAL_DIR = ROOT / "data" / "eval"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate the RAG pipeline against the golden set")
    ap.add_argument("--golden", type=Path, default=EVAL_DIR / "golden_set.jsonl")
    ap.add_argument("--corpus", type=Path, default=ROOT / "data" / "sample_pdfs",
                    help="<corpus>/<workspace_id>/*.pdf")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--chunk-size", type=int)
    ap.add_argument("--chunk-overlap", type=int)
    ap.add_argument("--embedding-provider", choices=["service", "fastembed", "hash"])
    ap.add_argument("--retrieval-only", action="store_true", help="LLM calls skip karo")
    ap.add_argument("--limit", type=int, help="sirf pehle N sawaal")
    ap.add_argument("--concurrency", type=int, default=4, help="parallel LLM calls")
    ap.add_argument("--judge-provider", choices=["ollama", "claude"], default=None,
                    help="default: wahi provider jo answers deta hai")
    ap.add_argument("--judge-model", default=None, help="default: provider ka configured model")
    ap.add_argument("--show-misses", type=int, default=10, help="kitne retrieval misses print karein")
    # Task 3
    ap.add_argument("--retrieval-mode", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--reranker", choices=["fastembed", "none"])
    ap.add_argument("--reranker-model")
    ap.add_argument("--candidate-k", type=int, help="re-ranker / hybrid legs ko kitne candidates")
    ap.add_argument("--tenancy", choices=["partition_key", "collection_per_workspace"])
    ap.add_argument("--no-bm25-stemming", action="store_true")
    ap.add_argument("--json-summary", action="store_true", help="last line: summary JSON (scripts ke liye)")
    return ap.parse_args()


def configure_env(args: argparse.Namespace) -> Path:
    """app.config import hone SE PEHLE env set karo (settings lru_cache hoti hain)."""
    index_path = EVAL_DIR / ".index" / "milvus_eval.db"
    if index_path.is_dir():
        shutil.rmtree(index_path)
    elif index_path.exists():
        index_path.unlink()
    index_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["RAG_MILVUS_URI"] = str(index_path)
    os.environ["RAG_COLLECTION_NAME"] = "eval_chunks"
    if args.chunk_size:
        os.environ["RAG_CHUNK_SIZE"] = str(args.chunk_size)
    if args.chunk_overlap is not None:
        os.environ["RAG_CHUNK_OVERLAP"] = str(args.chunk_overlap)
    if args.embedding_provider:
        os.environ["RAG_EMBEDDING_PROVIDER"] = args.embedding_provider
    for flag, env in (("retrieval_mode", "RAG_RETRIEVAL_MODE"), ("reranker", "RAG_RERANKER"),
                      ("reranker_model", "RAG_RERANKER_MODEL"), ("candidate_k", "RAG_CANDIDATE_K"),
                      ("tenancy", "RAG_TENANCY")):
        if getattr(args, flag) is not None:
            os.environ[env] = str(getattr(args, flag))
    if args.no_bm25_stemming:
        os.environ["RAG_BM25_STEMMING"] = "false"
    return index_path


# ------------------------------------------------------------------ steps
def load_golden(path: Path, limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def build_index(corpus: Path) -> dict[tuple[str, str], str]:
    """Corpus ko eval index mein daalo. Returns {(workspace, filename): full page text}."""
    from app.config import get_settings
    from app.embeddings import get_embedder
    from app.ingestion.chunker import chunk_pages
    from app.ingestion.parser import parse_pdf
    from app.vectorstore import get_vectorstore

    s, emb, vs = get_settings(), get_embedder(), get_vectorstore()
    texts: dict[tuple[str, str], str] = {}
    n_docs = n_chunks = 0
    for ws_dir in sorted(p for p in corpus.iterdir() if p.is_dir()):
        for pdf in sorted(ws_dir.glob("*.pdf")):
            pages = parse_pdf(pdf)
            texts[(ws_dir.name, pdf.name)] = " ".join(p.text for p in pages)
            chunks = chunk_pages(pages, s.chunk_size, s.chunk_overlap)
            vectors = emb.embed_documents([c.text for c in chunks])
            vs.insert_chunks(workspace_id=ws_dir.name, document_id=uuid.uuid4().hex,
                             filename=pdf.name, chunks=chunks, vectors=vectors)
            n_docs += 1
            n_chunks += len(chunks)
    print(f"Indexed {n_docs} documents -> {n_chunks} chunks "
          f"(chunk_size={s.chunk_size}, overlap={s.chunk_overlap}, embedder={s.embedding_provider})")
    print(f"Retrieval: mode={s.retrieval_mode} reranker={s.reranker} candidate_k={s.candidate_k} "
          f"tenancy={s.tenancy} bm25_stemming={s.bm25_stemming}")
    return texts


def validate_golden(golden: list[dict], texts: dict[tuple[str, str], str]) -> None:
    """Golden set khud galat ho to saare numbers bekaar — pehle ise check karo."""
    from evaluation.metrics import normalize
    problems = []
    for g in golden:
        key = (g["workspace_id"], g["source"]["filename"])
        if key not in texts:
            problems.append(f"{g['id']}: file not in corpus: {key}")
        elif normalize(g["source"]["evidence"]) not in normalize(texts[key]):
            problems.append(f"{g['id']}: evidence not found in {key[1]}: {g['source']['evidence']!r}")
    if problems:
        sys.exit("Golden set invalid:\n  " + "\n  ".join(problems))
    print(f"Golden set OK: {len(golden)} questions, every evidence found in its source PDF")


def run_retrieval(golden: list[dict], top_k: int) -> list[dict]:
    # Task 3: SAME pipeline jo /chat use karta hai (dense/BM25/hybrid + re-ranker)
    from app.retrieval import retrieve
    from evaluation.metrics import first_relevant_rank, hit_at_k, is_relevant, reciprocal_rank

    retrieve(golden[0]["workspace_id"], "warm up")      # model loading ko latency mein mat gino
    results = []
    for g in golden:
        t0 = time.perf_counter()
        sources = retrieve(g["workspace_id"], g["question"], top_k)
        rel = [is_relevant(s.filename, s.text, g["source"]["filename"], g["source"]["evidence"])
               for s in sources]
        results.append({
            **g,
            "retrieved": [{"filename": s.filename, "page": s.page, "score": s.score,
                           "relevant": r} for s, r in zip(sources, rel)],
            "rank": first_relevant_rank(rel),
            "hit": hit_at_k(rel, top_k),
            "hit1": hit_at_k(rel, 1),
            "rr": reciprocal_rank(rel, top_k),
            "retrieval_ms": round((time.perf_counter() - t0) * 1000, 1),
            "_sources": sources,
        })
    return results


async def run_answers(results: list[dict], judge, concurrency: int) -> None:
    from app.llm import get_llm

    llm = get_llm()
    sem = asyncio.Semaphore(concurrency)
    done = 0

    async def one(r: dict) -> None:
        nonlocal done
        async with sem:
            try:
                t0 = time.perf_counter()
                answer = "".join([p async for p in llm.stream_answer(r["question"], r["_sources"])])
                r["answer"] = answer
                r["generation_ms"] = round((time.perf_counter() - t0) * 1000)
                r.update(await judge.judge(r["question"], [s.text for s in r["_sources"]], answer))
            except Exception as e:  # ek row fail ho to poora eval nahi rukna chahiye
                r.update({"faithfulness": None, "relevance": None,
                          "judge_error": f"{type(e).__name__}: {e}"})
            done += 1
            print(f"\r  answers judged: {done}/{len(results)}", end="", flush=True)

    await asyncio.gather(*(one(r) for r in results))
    print()


# ------------------------------------------------------------------ report
def fmt(v: float | None) -> str:
    return "  n/a" if v is None else f"{v:5.3f}"


def summarize(rows: list[dict]) -> dict:
    from evaluation.metrics import mean
    lat = sorted(r["retrieval_ms"] for r in rows)
    return {
        "n": len(rows),
        "hit_rate": mean([r["hit"] for r in rows]),
        "hit_at_1": mean([r["hit1"] for r in rows]),
        "latency_p50_ms": lat[len(lat) // 2] if lat else None,
        "mrr": mean([r["rr"] for r in rows]),
        "faithfulness": mean([r.get("faithfulness") for r in rows]),
        "answer_relevance": mean([r.get("relevance") for r in rows]),
    }


def print_table(results: list[dict], k: int, answer_note: str | None) -> dict:
    groups = {"ALL": results}
    for ws in sorted({r["workspace_id"] for r in results}):
        groups[ws] = [r for r in results if r["workspace_id"] == ws]
    for cat in sorted({r["category"] for r in results if r.get("category")}):   # hard set: question type
        groups[f"cat:{cat}"] = [r for r in results if r.get("category") == cat]
    summaries = {name: summarize(rows) for name, rows in groups.items()}

    head = (f"{'subset':<13}{'N':>4}  {'hit@1':>7}  {'hit@' + str(k):>7}  {'MRR@' + str(k):>7}  "
            f"{'faithful':>8}  {'ans_rel':>7}  {'p50 ms':>7}")
    print("\n" + head + "\n" + "-" * len(head))
    for name, s in summaries.items():
        print(f"{name:<13}{s['n']:>4}  {fmt(s['hit_at_1']):>7}  {fmt(s['hit_rate']):>7}  {fmt(s['mrr']):>7}  "
              f"{fmt(s['faithfulness']):>8}  {fmt(s['answer_relevance']):>7}  {s['latency_p50_ms']:>7.1f}")
    print("-" * len(head))
    if answer_note:
        print(f"faithful / ans_rel: {answer_note}")
    errors = [r for r in results if r.get("judge_error")]
    if errors:
        print(f"{len(errors)} rows had judge/generation errors (excluded from averages), e.g. "
              f"{errors[0]['id']}: {errors[0]['judge_error']}")
    return summaries


def print_misses(results: list[dict], n: int) -> None:
    misses = [r for r in results if r["rank"] != 1]
    if not misses or n == 0:
        return
    print(f"\nNot ranked #1 ({len(misses)}):  [id] rank  question  ->  expected | got top-1")
    for r in sorted(misses, key=lambda r: (r["rank"] is not None, r["rank"] or 0))[:n]:
        got = r["retrieved"][0]["filename"] if r["retrieved"] else "-"
        rank = r["rank"] or "miss"
        print(f"  [{r['id']}] {rank!s:>4}  {r['question'][:55]:<55} -> "
              f"{r['source']['filename']} | {got}")


def main() -> None:
    args = parse_args()
    configure_env(args)
    sys.path.insert(0, str(ROOT))
    from app.config import get_settings

    t0 = time.perf_counter()
    golden = load_golden(args.golden, args.limit)
    texts = build_index(args.corpus)
    validate_golden(golden, texts)
    results = run_retrieval(golden, args.top_k)

    from app.llm import get_llm, resolve_provider
    from evaluation.judge import get_judge

    answer_note = None
    gen_provider = resolve_provider()
    judge_desc = None
    if args.retrieval_only:
        answer_note = "skipped (--retrieval-only)"
    elif gen_provider == "extractive":
        answer_note = "skipped: no LLM configured (set ollama_url or ANTHROPIC_API_KEY)"
    else:
        judge_provider = args.judge_provider or gen_provider
        judge = get_judge(judge_provider, args.judge_model)
        judge_desc = f"{judge_provider}:{judge.model}"
        gen_desc = f"{gen_provider}:{getattr(get_llm(), 'model', get_settings().llm_model)}"
        print(f"Generating {len(results)} answers with {gen_desc}, judging with {judge_desc} "
              f"(concurrency {args.concurrency})...")
        if judge_desc == gen_desc:
            print("  note: same model generates and judges (self-judging bias possible)")
        asyncio.run(run_answers(results, judge, args.concurrency))

    summaries = print_table(results, args.top_k, answer_note)
    print_misses(results, args.show_misses)

    from app.vectorstore import get_vectorstore
    s = get_settings()
    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({
        "config": {"top_k": args.top_k, "chunk_size": s.chunk_size, "chunk_overlap": s.chunk_overlap,
                   "embedding_provider": s.embedding_provider,
                   "embedding_model": get_vectorstore().embedder_id,
                   "retrieval_mode": s.retrieval_mode, "reranker": s.reranker,
                   "reranker_model": s.reranker_model if s.reranker != "none" else None,
                   "candidate_k": s.candidate_k, "tenancy": s.tenancy, "bm25_stemming": s.bm25_stemming,
                   "generator": None if answer_note else gen_provider, "judge": judge_desc,
                   "golden_set": str(args.golden.resolve().relative_to(ROOT)), "n": len(results)},
        "summary": summaries,
        "rows": [{k: v for k, v in r.items() if k != "_sources"} for r in results],
    }, indent=2, default=str))
    print(f"\nSaved {out.relative_to(ROOT)}  ({time.perf_counter() - t0:.1f}s)")
    if args.json_summary:
        print("SUMMARY_JSON " + json.dumps({"file": str(out.relative_to(ROOT)), "summary": summaries}))


if __name__ == "__main__":
    main()
