"""Task 3: before/after table. Har config ke liye eval.py chalata hai (fresh index, same golden set).

    python scripts/eval_compare.py                 # retrieval-only, saari configs (~2 min)
    python scripts/eval_compare.py --full          # baseline vs final: LLM answers + judge bhi (~5 min)
    python scripts/eval_compare.py --golden data/eval/golden_set_hard.jsonl   # mushkil sawaal

Output: markdown table (README mein paste karne layak) + har run ka JSON data/eval/results/ mein.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONFIGS = [
    ("Task 2 baseline: dense", ["--retrieval-mode", "dense", "--reranker", "none"]),
    ("BM25 only (no stemming)", ["--retrieval-mode", "bm25", "--reranker", "none", "--no-bm25-stemming"]),
    ("BM25 only (stemming)", ["--retrieval-mode", "bm25", "--reranker", "none"]),
    ("Hybrid: dense + BM25, RRF", ["--retrieval-mode", "hybrid", "--reranker", "none"]),
    ("Dense + re-rank (20 -> 5)", ["--retrieval-mode", "dense", "--reranker", "fastembed"]),
    ("Hybrid + re-rank (20 -> 5)", ["--retrieval-mode", "hybrid", "--reranker", "fastembed"]),
    # 10 candidates: corpus >> candidates (asli systems jaisa) -> yahan first stage ki quality dikhti hai
    ("Dense + re-rank (10 -> 5)", ["--retrieval-mode", "dense", "--reranker", "fastembed", "--candidate-k", "10"]),
    ("Hybrid + re-rank (10 -> 5)", ["--retrieval-mode", "hybrid", "--reranker", "fastembed", "--candidate-k", "10"]),
    ("Hybrid + re-rank, collection-per-workspace",
     ["--retrieval-mode", "hybrid", "--reranker", "fastembed", "--tenancy", "collection_per_workspace"]),
]
FULL = [CONFIGS[0], CONFIGS[5]]   # LLM judge mehenga hai: sirf before vs after


def run(args: list[str], attempts: int = 3) -> dict:
    cmd = [sys.executable, str(ROOT / "eval.py"), "--json-summary", "--show-misses", "0", *args]
    for attempt in range(1, attempts + 1):
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        line = next((ln for ln in out.stdout.splitlines() if ln.startswith("SUMMARY_JSON ")), None)
        if not out.returncode and line:
            return json.loads(line.removeprefix("SUMMARY_JSON "))
        # Remote embedding/LLM server kabhi-kabhi connection tod deta hai: poora run dobara
        print(f"  attempt {attempt} failed: {out.stderr.strip().splitlines()[-1:]}", file=sys.stderr)
    sys.exit(f"eval failed: {' '.join(args)}\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")


def f(v) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="baseline vs final with LLM answers + judge")
    ap.add_argument("--golden", help="golden set path (default: data/eval/golden_set.jsonl)")
    a = ap.parse_args()
    configs = FULL if a.full else CONFIGS
    extra = [] if a.full else ["--retrieval-only"]
    if a.golden:
        extra += ["--golden", a.golden]

    rows = []
    for name, args in configs:
        print(f"running: {name} ...", file=sys.stderr, flush=True)
        res = run([*args, *extra])
        rows.append((name, res["summary"]["ALL"], res["file"], res["summary"]))

    base = rows[0][1]
    cats = sorted(k for k in rows[0][3] if k.startswith("cat:"))      # hard set: per question type MRR
    head = ("| Config | hit@1 | hit@5 | MRR@5 | " + ("faithful | ans_rel | " if a.full else "")
            + "".join(f"MRR {c[4:]} | " for c in cats) + "p50 ms |")
    print("\n" + head)
    print("|" + "---|" * (head.count("|") - 1))
    for name, s, _, allsum in rows:
        d = s["mrr"] - base["mrr"]
        mrr = f(s["mrr"]) + ("" if s is base else f" ({d:+.3f})")
        cells = [name, f(s["hit_at_1"]), f(s["hit_rate"]), mrr]
        if a.full:
            cells += [f(s["faithfulness"]), f(s["answer_relevance"])]
        cells += [f(allsum[c]["mrr"]) for c in cats]
        cells.append(f"{s['latency_p50_ms']:.0f}")
        print("| " + " | ".join(cells) + " |")
    print("\nRuns: " + ", ".join(Path(r[2]).name for r in rows))


if __name__ == "__main__":
    main()
