"""Task 3: multi-tenancy strategies ka comparison (Milvus Lite).

    python scripts/bench_tenancy.py                       # 30 workspaces x 40 chunks
    python scripts/bench_tenancy.py --workspaces 100      # zyada tenants

Dono strategies par SAME synthetic data (random 384-dim vectors + random words):
  * setup: N workspaces mein data daalna (collections banana + insert)
  * search latency: random workspace mein dense aur hybrid search (p50 / p95)
  * tenant offboarding: ek workspace ka saara data hatana
  * BM25 cross-tenant leakage: kya dusre workspaces ka data workspace A ke BM25 scores badalta hai?
    (BM25 ka IDF = "ye shabd kitna common hai", corpus statistics se aata hai. Agar stats poore
    collection ke hote, to A apne scores dekh ke andaza laga sakta ki B ke docs mein kya hai.)
    Control row: A ke APNE workspace mein data badle to score badalna chahiye (test sensitive hai).
"""
import argparse
import random
import shutil
import statistics
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ingestion.chunker import Chunk  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402

DIM = 384
VOCAB = [f"word{i}" for i in range(2000)]


def rand_vec(rng: random.Random) -> list[float]:
    v = [rng.gauss(0, 1) for _ in range(DIM)]
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v]


def rand_text(rng: random.Random) -> str:
    return " ".join(rng.choices(VOCAB, k=60))


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def bench(tenancy: str, n_ws: int, n_chunks: int, n_queries: int, seed: int) -> dict:
    rng = random.Random(seed)
    tmp = Path(tempfile.mkdtemp(prefix=f"bench_{tenancy}_"))
    vs = VectorStore(str(tmp / "b.db"), "bench", DIM, embedder_id="bench", tenancy=tenancy)
    wss = [f"ws_{i:03d}" for i in range(n_ws)]

    t0 = time.perf_counter()
    for ws in wss:
        chunks = [Chunk(text=rand_text(rng), page=1, chunk_index=i) for i in range(n_chunks)]
        vs.insert_chunks(workspace_id=ws, document_id=uuid.uuid4().hex, filename="f.pdf",
                         chunks=chunks, vectors=[rand_vec(rng) for _ in chunks])
    setup_s = time.perf_counter() - t0

    lat = {"dense": [], "hybrid": []}
    for mode in lat:
        for _ in range(n_queries):
            ws = rng.choice(wss)
            q = " ".join(rng.choices(VOCAB, k=5))
            t = time.perf_counter()
            hits = vs.search(workspace_id=ws, query_vector=rand_vec(rng), query_text=q, top_k=5, mode=mode)
            lat[mode].append((time.perf_counter() - t) * 1000)
            assert len(hits) == 5

    # ---- BM25 cross-tenant leakage
    vs.insert_chunks(workspace_id="victim", document_id=uuid.uuid4().hex, filename="v.pdf",
                     chunks=[Chunk(text="zebra launch code is purple", page=1, chunk_index=0)],
                     vectors=[rand_vec(rng)])

    def victim_score() -> float:
        return vs.search(workspace_id="victim", query_vector=None, query_text="zebra",
                         top_k=1, mode="bm25")[0].score

    before = victim_score()
    # 50 alag tenants (partition key ~16 hash partitions mein baant-ta hai: kai victim ke saath share honge)
    for i in range(50):
        other = [Chunk(text="zebra " + rand_text(rng), page=1, chunk_index=j) for j in range(20)]
        vs.insert_chunks(workspace_id=f"other_{i:02d}", document_id=uuid.uuid4().hex, filename="o.pdf",
                         chunks=other, vectors=[rand_vec(rng) for _ in other])
    after = victim_score()
    # Control: victim ke APNE workspace mein "zebra" docs -> score badalna chahiye (test sensitive hai)
    own = [Chunk(text="zebra " + rand_text(rng), page=1, chunk_index=j) for j in range(20)]
    vs.insert_chunks(workspace_id="victim", document_id=uuid.uuid4().hex, filename="v2.pdf",
                     chunks=own, vectors=[rand_vec(rng) for _ in own])
    control = victim_score()

    t = time.perf_counter()
    vs.drop_workspace(wss[0])
    drop_ms = (time.perf_counter() - t) * 1000
    assert vs.count(wss[0]) == 0

    disk_mb = sum(f.stat().st_size for f in tmp.rglob("*") if f.is_file()) / 1e6
    n_collections = len(vs.workspace_collections())
    shutil.rmtree(tmp, ignore_errors=True)
    return {
        "setup_s": setup_s, "collections": n_collections, "disk_mb": disk_mb,
        "dense_p50": statistics.median(lat["dense"]), "dense_p95": pct(lat["dense"], 0.95),
        "hybrid_p50": statistics.median(lat["hybrid"]), "hybrid_p95": pct(lat["hybrid"], 0.95),
        "drop_ms": drop_ms, "bm25_before": before, "bm25_after": after, "bm25_control": control,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspaces", type=int, default=30)
    ap.add_argument("--chunks", type=int, default=40, help="chunks per workspace")
    ap.add_argument("--queries", type=int, default=100)
    a = ap.parse_args()

    res = {}
    for tenancy in ("partition_key", "collection_per_workspace"):
        print(f"benchmarking {tenancy} ...", file=sys.stderr, flush=True)
        res[tenancy] = bench(tenancy, a.workspaces, a.chunks, a.queries, seed=7)

    pk, cw = res["partition_key"], res["collection_per_workspace"]
    print(f"\n{a.workspaces} workspaces x {a.chunks} chunks, {a.queries} queries per mode (Milvus Lite)\n")
    print("| Metric | partition_key | collection_per_workspace |")
    print("|---|---|---|")
    rows = [
        ("Setup (create + insert)", "setup_s", "{:.1f} s"),
        ("Collections", "collections", "{}"),
        ("Disk", "disk_mb", "{:.1f} MB"),
        ("Dense search p50 / p95", None, None),
        ("Hybrid search p50 / p95", None, None),
        ("Offboard 1 workspace", "drop_ms", "{:.0f} ms"),
        ("BM25 score of victim doc: before -> after 50 other tenants add 1000 'zebra' chunks", None, None),
        ("Control: victim's OWN workspace adds 20 'zebra' chunks", "bm25_control", "{:.3f}"),
    ]
    for label, key, fmt in rows:
        if key:
            cells = [fmt.format(r[key]) for r in (pk, cw)]
        elif label.startswith("Dense"):
            cells = [f"{r['dense_p50']:.1f} / {r['dense_p95']:.1f} ms" for r in (pk, cw)]
        elif label.startswith("Hybrid"):
            cells = [f"{r['hybrid_p50']:.1f} / {r['hybrid_p95']:.1f} ms" for r in (pk, cw)]
        else:
            cells = [f"{r['bm25_before']:.3f} -> {r['bm25_after']:.3f}"
                     + (" (CHANGED)" if abs(r['bm25_before'] - r['bm25_after']) > 1e-6 else " (same)")
                     for r in (pk, cw)]
        print(f"| {label} | {cells[0]} | {cells[1]} |")


if __name__ == "__main__":
    main()
