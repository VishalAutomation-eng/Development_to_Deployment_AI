"""Step 4 — STORE + RETRIEVE: Milvus (Lite) vector database.

Milvus Lite = Milvus ka embedded version, ek local .db file. Code wahi rehta hai;
production mein sirf `milvus_uri` ko "http://milvus-host:19530" kar do.

Workspace isolation (multi-tenancy):
  * Har chunk ke saath `workspace_id` store hota hai.
  * `workspace_id` ko PARTITION KEY banaya hai -> Milvus internally workspace ke
    hisaab se data ko partitions mein rakhta hai, search sirf us partition mein hoti hai.
  * Upar se har search mein filter `workspace_id == "<id>"` lagta hai — yahi
    asli guarantee hai ki dusre workspace ka chunk kabhi return nahi hoga.

pymilvus ka MilvusClient synchronous hai, isliye async code se ise
asyncio.to_thread(...) ke through bulate hain (event loop block nahi hota).
"""
import re
import threading
from functools import lru_cache

from pymilvus import DataType, MilvusClient

from .config import get_settings
from .ingestion.chunker import Chunk
from .schemas import WORKSPACE_PATTERN, Source

_WS_RE = re.compile(WORKSPACE_PATTERN)
_EMBEDDER_PROP = "rag.embedder"
_DOC_RE = re.compile(r"^[0-9a-f]{32}$")  # document_id = uuid4().hex


def _ws_filter(workspace_id: str) -> str:
    if not _WS_RE.fullmatch(workspace_id):
        raise ValueError(f"invalid workspace_id: {workspace_id!r}")
    return f'workspace_id == "{workspace_id}"'


class VectorStore:
    def __init__(self, uri: str, collection: str, dim: int, embedder_id: str = ""):
        self.client = MilvusClient(uri=uri)
        self.collection = collection
        self.dim = dim
        # Collection kis embedding model se bana — collection property mein record. Dusre model ke
        # vectors (same dim!) mix ho jaayein to search chupchaap kachra deti hai; isliye mismatch = error.
        self.embedder_id = embedder_id
        self._lock = threading.Lock()  # Milvus Lite ek-process file DB; writes serialize karo
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.has_collection(self.collection):
            props = self.client.describe_collection(self.collection).get("properties") or {}
            stored = props.get(_EMBEDDER_PROP, "")
            if self.embedder_id and stored != self.embedder_id:
                raise RuntimeError(
                    f"Collection '{self.collection}' was built with [{stored or 'unknown embedder'}] but the current "
                    f"embedder is [{self.embedder_id}]. Re-index into a new collection "
                    f"(set RAG_COLLECTION_NAME) or delete the old index.")
            # restart ke baad collection 'released' state mein hota hai — search se pehle load
            self.client.load_collection(self.collection)
            return
        schema = self.client.create_schema(auto_id=True, enable_dynamic_field=False)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self.dim)
        schema.add_field("workspace_id", DataType.VARCHAR, max_length=64, is_partition_key=True)
        schema.add_field("document_id", DataType.VARCHAR, max_length=64)
        schema.add_field("filename", DataType.VARCHAR, max_length=512)
        schema.add_field("page", DataType.INT64)
        schema.add_field("chunk_index", DataType.INT64)
        schema.add_field("text", DataType.VARCHAR, max_length=8192)

        index_params = self.client.prepare_index_params()
        # COSINE: normalized embeddings ke liye standard. AUTOINDEX Lite + server dono pe chalta hai.
        index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
        self.client.create_collection(self.collection, schema=schema, index_params=index_params)
        if self.embedder_id:  # Milvus Lite `description` ignore karta hai; properties kaam karti hain
            self.client.alter_collection_properties(
                self.collection, properties={_EMBEDDER_PROP: self.embedder_id})

    def insert_chunks(
        self, *, workspace_id: str, document_id: str, filename: str,
        chunks: list[Chunk], vectors: list[list[float]],
    ) -> int:
        rows = [
            {
                "vector": vec,
                "workspace_id": workspace_id,
                "document_id": document_id,
                "filename": filename[:512],
                "page": c.page,
                "chunk_index": c.chunk_index,
                "text": c.text[:8000],
            }
            for c, vec in zip(chunks, vectors, strict=True)
        ]
        with self._lock:
            # bade docs ko batches mein insert karo
            for i in range(0, len(rows), 500):
                self.client.insert(self.collection, rows[i:i + 500])
        return len(rows)

    def search(self, *, workspace_id: str, query_vector: list[float], top_k: int) -> list[Source]:
        # Milvus Lite filter templating (filter_params) support nahi karta, isliye
        # expression string banate hain — par pehle strict validation, taaki
        # `x" or workspace_id != "` jaisa injection possible hi na ho.
        flt = _ws_filter(workspace_id)
        with self._lock:
            results = self.client.search(
                self.collection,
                data=[query_vector],
                limit=top_k,
                filter=flt,
                output_fields=["document_id", "filename", "page", "chunk_index", "text"],
            )
        hits = results[0] if results else []
        return [
            Source(
                document_id=h["entity"]["document_id"],
                filename=h["entity"]["filename"],
                page=h["entity"]["page"],
                chunk_index=h["entity"]["chunk_index"],
                score=round(float(h["distance"]), 4),
                text=h["entity"]["text"],
            )
            for h in hits
        ]

    def delete_document(self, *, workspace_id: str, document_id: str) -> None:
        """Ek document ke saare chunks hatao. workspace_id bhi filter mein hai —
        galti se bhi dusre workspace ka data delete na ho.
        Ingestion retry se pehle bhi call hota hai (idempotency: aadhe-adhure chunks saaf)."""
        if not _DOC_RE.fullmatch(document_id):
            raise ValueError(f"invalid document_id: {document_id!r}")
        flt = f'{_ws_filter(workspace_id)} and document_id == "{document_id}"'
        with self._lock:
            self.client.delete(self.collection, filter=flt)

    def count(self, workspace_id: str | None = None) -> int:
        flt = _ws_filter(workspace_id) if workspace_id else ""
        with self._lock:
            res = self.client.query(self.collection, filter=flt, output_fields=["count(*)"])
        return int(res[0]["count(*)"]) if res else 0


@lru_cache
def get_vectorstore() -> VectorStore:
    from .embeddings import get_embedder
    s = get_settings()
    emb = get_embedder()
    return VectorStore(s.milvus_uri, s.collection_name, s.embedding_dim,
                       embedder_id=f"{s.embedding_provider}:{emb.model_name}")
