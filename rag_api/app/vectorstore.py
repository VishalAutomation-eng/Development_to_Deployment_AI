"""STORE + RETRIEVE: Milvus (Lite) vector database.

Milvus Lite = Milvus ka embedded version, ek local .db file. Code wahi rehta hai;
production mein sirf `milvus_uri` ko "http://milvus-host:19530" kar do.

Task 3 mein do badi cheezein:

1. HYBRID SEARCH (dense + BM25)
   Har chunk ke do representations:
     * `vector`  : dense embedding (meaning: "vacation" ~ "annual leave")
     * `sparse`  : BM25 (exact words: error codes, naam, numbers jaise "19530")
   `sparse` ko Milvus khud banata hai: schema mein BM25 Function hai jo `bm25_text` field se
   sparse vector generate karta hai (insert pe bhi, query pe bhi). Hum sirf text dete hain.
   Dono ki ranked lists ko Reciprocal Rank Fusion (RRF) jodta hai:
       score(chunk) = sum over lists  1 / (rrf_k + rank_in_that_list)
   Scores ke scale alag hain (cosine 0..1, BM25 0..∞), isliye scores nahi, RANKS jodte hain.
   Round-robin (ek dense, ek BM25, ...) ke ulat, jo chunk DONO lists mein upar hai woh upar aata hai.

2. MULTI-TENANCY: do strategies (settings.tenancy), dono same interface:
   * "partition_key": ek collection; `workspace_id` partition key hai (Milvus andar se workspace ke
     hisaab se data alag rakhta hai) + har query mein `workspace_id == "..."` filter.
   * "collection_per_workspace": har workspace ka apna collection (physical isolation; workspace
     delete = collection drop). Defense in depth: yahan bhi workspace filter lagta hai.
   Comparison: README "Task 3" + scripts/bench_tenancy.py.

pymilvus ka MilvusClient synchronous hai, isliye async code se ise
asyncio.to_thread(...) ke through bulate hain (event loop block nahi hota).
"""
import re
import threading
from functools import lru_cache

from pymilvus import AnnSearchRequest, DataType, Function, FunctionType, MilvusClient, RRFRanker

from .config import get_settings
from .ingestion.chunker import Chunk
from .schemas import WORKSPACE_PATTERN, Source
from .text import bm25_text

_WS_RE = re.compile(WORKSPACE_PATTERN)
_DOC_RE = re.compile(r"^[0-9a-f]{32}$")  # document_id = uuid4().hex
_EMBEDDER_PROP = "rag.embedder"
_BM25_PROP = "rag.bm25"
_OUTPUT = ["document_id", "filename", "page", "chunk_index", "text"]

TENANCY_MODES = ("partition_key", "collection_per_workspace")
RETRIEVAL_MODES = ("dense", "bm25", "hybrid")


def _check_ws(workspace_id: str) -> str:
    if not _WS_RE.fullmatch(workspace_id):
        raise ValueError(f"invalid workspace_id: {workspace_id!r}")
    return workspace_id


def _ws_filter(workspace_id: str) -> str:
    # Milvus Lite filter templating (filter_params) support nahi karta, isliye expression string
    # banate hain. Pehle strict validation: `x" or workspace_id != "` jaisa injection possible hi nahi.
    return f'workspace_id == "{_check_ws(workspace_id)}"'


def _encode_ws(workspace_id: str) -> str:
    """Collection naam mein sirf [A-Za-z0-9_] chalte hain; workspace_id mein '-' bhi ho sakta hai.
    Injective mapping ('_' -> '_0', '-' -> '_1'): do alag workspaces kabhi same collection nahi paate."""
    return _check_ws(workspace_id).replace("_", "_0").replace("-", "_1")


class VectorStore:
    def __init__(self, uri: str, collection: str, dim: int, embedder_id: str = "",
                 tenancy: str = "partition_key", bm25_stemming: bool = True):
        if tenancy not in TENANCY_MODES:
            raise ValueError(f"tenancy must be one of {TENANCY_MODES}, got {tenancy!r}")
        self.client = MilvusClient(uri=uri)
        self.collection = collection          # partition_key: collection naam; per-workspace: prefix
        self.dim = dim
        self.tenancy = tenancy
        self.bm25_stemming = bm25_stemming
        # Collection kis embedding model se bana: property mein record. Dusre model ke vectors
        # (same dim!) mix ho jaayein to search chupchaap kachra deti hai, isliye mismatch = error.
        self.embedder_id = embedder_id
        self.bm25_id = "snowball-en" if bm25_stemming else "plain"
        self._lock = threading.RLock()  # Milvus Lite ek-process file DB; calls serialize karo
        self._ready: set[str] = set()
        if tenancy == "partition_key":
            self._ensure(self.collection)

    # ------------------------------------------------------------------ collections
    def collection_for(self, workspace_id: str) -> str:
        if self.tenancy == "partition_key":
            _check_ws(workspace_id)
            return self.collection
        return f"{self.collection}__ws_{_encode_ws(workspace_id)}"

    def _ensure(self, name: str, create: bool = True) -> bool:
        """Collection ready (loaded) hai? Nahi hai to banao (create=True). Returns: exists."""
        if name in self._ready:
            return True
        with self._lock:
            if self.client.has_collection(name):
                self._check_compatible(name)
                # restart ke baad collection 'released' state mein hota hai: search se pehle load
                self.client.load_collection(name)
            elif create:
                self._create(name)
            else:
                return False
            self._ready.add(name)
            return True

    def _check_compatible(self, name: str) -> None:
        props = self.client.describe_collection(name).get("properties") or {}
        for prop, want in ((_EMBEDDER_PROP, self.embedder_id), (_BM25_PROP, self.bm25_id)):
            have = props.get(prop, "")
            if want and have != want:
                raise RuntimeError(
                    f"Collection '{name}' was built with {prop}=[{have or 'unknown'}] but the current "
                    f"setting is [{want}]. Re-index into a new collection (set RAG_COLLECTION_NAME) "
                    f"or delete the old index.")

    def _create(self, name: str) -> None:
        schema = self.client.create_schema(auto_id=True, enable_dynamic_field=False)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self.dim)
        schema.add_field("workspace_id", DataType.VARCHAR, max_length=64,
                         is_partition_key=self.tenancy == "partition_key")
        schema.add_field("document_id", DataType.VARCHAR, max_length=64)
        schema.add_field("filename", DataType.VARCHAR, max_length=512)
        schema.add_field("page", DataType.INT64)
        schema.add_field("chunk_index", DataType.INT64)
        schema.add_field("text", DataType.VARCHAR, max_length=8192)
        # BM25 input: normalized text (app/text.py). Milvus ka analyzer isko tokens mein todta hai.
        schema.add_field("bm25_text", DataType.VARCHAR, max_length=8192, enable_analyzer=True,
                         analyzer_params={"tokenizer": "standard", "filter": ["lowercase"]})
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        # Milvus built-in BM25: bm25_text -> sparse vector (insert aur search dono pe, server-side)
        schema.add_function(Function(name="bm25", function_type=FunctionType.BM25,
                                     input_field_names=["bm25_text"], output_field_names=["sparse"]))

        index_params = self.client.prepare_index_params()
        # COSINE: normalized embeddings ke liye standard. AUTOINDEX Lite + server dono pe chalta hai.
        index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
        index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        self.client.create_collection(name, schema=schema, index_params=index_params)
        # Milvus Lite `description` ignore karta hai; properties kaam karti hain
        self.client.alter_collection_properties(
            name, properties={_EMBEDDER_PROP: self.embedder_id, _BM25_PROP: self.bm25_id})

    def workspace_collections(self) -> list[str]:
        with self._lock:
            names = self.client.list_collections()
        if self.tenancy == "partition_key":
            return [n for n in names if n == self.collection]
        return sorted(n for n in names if n.startswith(f"{self.collection}__ws_"))

    # ------------------------------------------------------------------ write
    def insert_chunks(
        self, *, workspace_id: str, document_id: str, filename: str,
        chunks: list[Chunk], vectors: list[list[float]],
    ) -> int:
        name = self.collection_for(workspace_id)
        self._ensure(name)
        rows = [
            {
                "vector": vec,
                "workspace_id": workspace_id,
                "document_id": document_id,
                "filename": filename[:512],
                "page": c.page,
                "chunk_index": c.chunk_index,
                "text": c.text[:8000],
                "bm25_text": bm25_text(c.text[:8000], self.bm25_stemming)[:8000],
            }
            for c, vec in zip(chunks, vectors, strict=True)
        ]
        with self._lock:
            for i in range(0, len(rows), 500):  # bade docs ko batches mein insert karo
                self.client.insert(name, rows[i:i + 500])
        return len(rows)

    def delete_document(self, *, workspace_id: str, document_id: str) -> None:
        """Ek document ke saare chunks hatao. workspace_id bhi filter mein hai:
        galti se bhi dusre workspace ka data delete na ho.
        Ingestion retry se pehle bhi call hota hai (idempotency: aadhe-adhure chunks saaf)."""
        if not _DOC_RE.fullmatch(document_id):
            raise ValueError(f"invalid document_id: {document_id!r}")
        name = self.collection_for(workspace_id)
        if not self._ensure(name, create=False):
            return
        with self._lock:
            self.client.delete(name, filter=f'{_ws_filter(workspace_id)} and document_id == "{document_id}"')

    def drop_workspace(self, workspace_id: str) -> None:
        """Tenant offboarding. Per-workspace: ek drop_collection. Partition key: delete-by-filter
        (data turant hidden, disk se compaction ke baad hatta hai)."""
        name = self.collection_for(workspace_id)
        with self._lock:
            if self.tenancy == "collection_per_workspace":
                if self.client.has_collection(name):
                    self.client.drop_collection(name)
                self._ready.discard(name)
            else:
                self.client.delete(name, filter=_ws_filter(workspace_id))

    # ------------------------------------------------------------------ read
    def search(self, *, workspace_id: str, query_vector: list[float] | None, query_text: str,
               top_k: int, mode: str = "dense", rrf_k: int = 60,
               leg_k: int | None = None) -> list[Source]:
        """leg_k: hybrid mein har leg (dense, BM25) kitne candidates laaye, fusion se pehle.
        Gehri lists = RRF ko dono lists mein overlap dhoondhne ki jagah (default: top_k)."""
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {RETRIEVAL_MODES}, got {mode!r}")
        name = self.collection_for(workspace_id)
        flt = _ws_filter(workspace_id)
        if not self._ensure(name, create=False):
            return []      # per-workspace: is workspace ne abhi kuch upload hi nahi kiya

        q_bm25 = bm25_text(query_text, self.bm25_stemming) if mode != "dense" else ""
        if mode != "dense" and not q_bm25:
            mode = "dense"     # sawaal mein sirf stopwords the: BM25 ke paas kuch nahi
        if mode != "bm25" and query_vector is None:
            raise ValueError("query_vector required for dense/hybrid search")

        with self._lock:
            if mode == "dense":
                res = self.client.search(name, data=[query_vector], anns_field="vector", limit=top_k,
                                         filter=flt, output_fields=_OUTPUT)
            elif mode == "bm25":
                res = self.client.search(name, data=[q_bm25], anns_field="sparse", limit=top_k,
                                         filter=flt, output_fields=_OUTPUT)
            else:
                # Dono legs mein SAME workspace filter (ek bhi leg filter bhoola = data leak)
                reqs = [
                    AnnSearchRequest(data=[query_vector], anns_field="vector", param={},
                                     limit=max(top_k, leg_k or 0), expr=flt),
                    AnnSearchRequest(data=[q_bm25], anns_field="sparse", param={},
                                     limit=max(top_k, leg_k or 0), expr=flt),
                ]
                res = self.client.hybrid_search(name, reqs, ranker=RRFRanker(rrf_k), limit=top_k,
                                                output_fields=_OUTPUT)
        hits = res[0] if res else []
        return [
            Source(
                document_id=h["entity"]["document_id"],
                filename=h["entity"]["filename"],
                page=h["entity"]["page"],
                chunk_index=h["entity"]["chunk_index"],
                # cosine (dense) | BM25 (Lite negative lautata hai, isliye abs) | RRF score (hybrid)
                score=round(abs(float(h["distance"])), 4),
                text=h["entity"]["text"],
            )
            for h in hits
        ]

    def has_document(self, *, workspace_id: str, document_id: str) -> bool:
        name = self.collection_for(workspace_id)
        if not self._ensure(name, create=False):
            return False
        with self._lock:
            res = self.client.query(name, filter=f'{_ws_filter(workspace_id)} and document_id == "{document_id}"',
                                    output_fields=["id"], limit=1)
        return bool(res)

    def count(self, workspace_id: str | None = None) -> int:
        if workspace_id is None:
            names, flt = self.workspace_collections(), ""
        else:
            names, flt = [self.collection_for(workspace_id)], _ws_filter(workspace_id)
        total = 0
        for name in names:
            if not self._ensure(name, create=False):
                continue
            with self._lock:
                res = self.client.query(name, filter=flt, output_fields=["count(*)"])
            total += int(res[0]["count(*)"]) if res else 0
        return total


@lru_cache
def get_vectorstore() -> VectorStore:
    from .embeddings import get_embedder
    s = get_settings()
    emb = get_embedder()
    return VectorStore(s.milvus_uri, s.collection_name, s.embedding_dim,
                       embedder_id=f"{s.embedding_provider}:{emb.model_name}",
                       tenancy=s.tenancy, bm25_stemming=s.bm25_stemming)
