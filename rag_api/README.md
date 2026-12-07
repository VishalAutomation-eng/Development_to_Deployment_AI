# RAG API (Task 1 to Task 6)

FastAPI + Milvus Lite + fastembed + Claude. PDF upload karo, background mein index hota hai,
aur `/chat` pe SSE se streaming answer milta hai. Har workspace ka data alag rehta hai.

- **Task 1:** baseline pipeline (upload, ingestion, streaming chat, workspace filter)
- **Task 2:** evaluation harness: 50 sawaalon ka golden set, hit@5 + MRR, faithfulness + answer relevance
  (LLM-as-judge), aur `python eval.py`. [Neeche Task 2 section](#task-2-evaluation-harness) dekho.
- **Task 3:** hybrid search (Milvus built-in BM25 + dense, RRF fusion), cross-encoder re-ranker (top-20 -> top-5),
  dono multi-tenancy strategies (partition key vs collection-per-workspace) ka comparison, JWT + membership check,
  aur isolation tests. [Neeche Task 3 section](#task-3-better-retrieval--real-isolation) dekho.
- **Task 4:** structured extraction: invoice PDF -> Pydantic JSON, validation fail pe error ke saath retry,
  aakhri fallback regex. 10 invoices pe field-level accuracy. [Neeche Task 4 section](#task-4-structured-extraction-invoices) dekho.
- **Task 5:** LangGraph research agent: multi-part sawaal -> sub-questions -> parallel retrieve -> combined
  report -> **human approval pause** -> final. Guardrails (steps, token budget, timeout, revisions), aur search
  tool ek **MCP server** (`rag-search`) jise MCP client (agent khud, ya Claude Code) use karta hai.
  [Neeche Task 5 section](#task-5-langgraph-agent--mcp) dekho.
- **Task 6:** QLoRA fine-tune (Qwen2.5-1.5B, Colab T4) on invoice → JSON; base + prompt vs fine-tuned on the same
  test set. [Neeche Task 6 section](#task-6-qlora-fine-tune-invoice--json) dekho.
- **Extra (hardening):** API key auth, SQLite mein persistent jobs + restart recovery, document list/delete,
  duplicate detection. Yeh Task 2 ka spec aane se pehle bana tha, aur [alag section](#extra-hardening-auth-persistent-jobs-document-management) mein hai.

**Models:** answers aur judge ke liye self-hosted `gpt-oss:120b` (vLLM, OpenAI-compatible), aur embeddings
aapki GPU Embedding Service (`POST /embed`, `all-MiniLM-L12-v2`) se. Dono `.env` mein configure hain.
Claude aur local fastembed bhi switch karke chal sakte hain (`RAG_LLM_PROVIDER`, `RAG_EMBEDDING_PROVIDER`).

## Quick start

```bash
cd rag_api
uv venv .venv --python 3.10 && uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate

# .env mein: EMBEDDING_SERVICE_URL, RAG_EMBEDDING_PROVIDER=service, ollama_url, ollama_model
export RAG_ADMIN_TOKEN=dev-admin             # /admin/keys ke liye
uvicorn app.main:app --port 8010             # docs: http://127.0.0.1:8010/docs

# har workspace ki apni API key (sirf ek baar dikhti hai)
HR=$(python scripts/create_api_key.py hr)
ENG=$(python scripts/create_api_key.py engineering)

# 25 sample PDFs, 2 workspaces
python scripts/generate_sample_pdfs.py
python scripts/bulk_upload.py data/sample_pdfs/engineering --api-key $ENG
python scripts/bulk_upload.py data/sample_pdfs/hr          --api-key $HR

python scripts/chat_client.py "How many days of annual leave do I get?" --api-key $HR
pytest -q                                    # 80 tests, offline (servers call nahi karte)
python eval.py                               # Task 2: score table
```

curl se:
```bash
curl -X POST localhost:8010/admin/keys -H "Authorization: Bearer $RAG_ADMIN_TOKEN" \
     -H 'content-type: application/json' -d '{"workspace_id":"hr"}'   # -> {"api_key": "rag_..."}
curl -F file=@my.pdf localhost:8010/upload -H "Authorization: Bearer $HR"        # -> 202 {job_id}
curl localhost:8010/jobs/<job_id>          -H "Authorization: Bearer $HR"        # -> status
curl localhost:8010/documents              -H "Authorization: Bearer $HR"        # -> list
curl -X DELETE localhost:8010/documents/<document_id> -H "Authorization: Bearer $HR"   # -> 204
curl -N localhost:8010/chat -H "Authorization: Bearer $HR" \
     -H 'content-type: application/json' -d '{"question":"leave policy?"}'
```

## Folder structure

```
rag_api/
├── app/
│   ├── config.py            settings (env vars, prefix RAG_)
│   ├── schemas.py           Pydantic request/response models
│   ├── ingestion/
│   │   ├── parser.py        PDF -> pages (pypdf)
│   │   └── chunker.py       pages -> overlapping chunks
│   ├── embeddings.py        text -> vector (fastembed / hash fake)
│   ├── vectorstore.py       Milvus Lite: dense / BM25 / hybrid (RRF) search, 2 tenancy strategies
│   ├── text.py              [Task 3] BM25 text normalization (stemming, stopwords)
│   ├── reranker.py          [Task 3] cross-encoder re-ranker (fastembed ONNX)
│   ├── retrieval.py         [Task 3] pipeline: hybrid search -> re-rank (chat + eval dono yahi use karte)
│   ├── extraction/          [Task 4] schemas.py (Invoice + business rules), extractor.py (retry loop),
│   │                        client.py (guided JSON), fallback.py (regex), pdftext.py (layout text)
│   ├── agent/               [Task 5] graph.py (LangGraph: nodes + guardrails), runner.py (start / decide /
│   │                        timeout / ownership), tools.py (search: in-process ya MCP client)
│   ├── mcp_server.py        [Task 5] `rag-search` MCP server (search_documents, list_documents)
│   ├── metrics.py           Prometheus metrics (chat, ingestion, retrieval stages, extraction, agent)
│   ├── jobs.py              IngestionQueue (async worker pool, restart recovery)
│   ├── db.py                SQLite: workspaces, api_keys, documents/jobs, users, memberships
│   ├── auth.py              API key -> workspace, ya JWT + X-Workspace-ID + membership check
│   ├── llm.py               Claude streaming (+ offline fallback)
│   └── main.py              FastAPI routes, SSE
├── evaluation/              [Task 2] metrics.py (hit@k, MRR), judge.py (faithfulness, relevance),
│                            [Task 4] extraction_metrics.py (field-by-field scoring)
├── eval.py                  [Task 2] ek command: index -> retrieve -> answer -> judge -> table
├── scripts/                 sample PDFs, bulk upload, SSE chat client, create_api_key,
│                            [Task 3] eval_compare.py (before/after table), bench_tenancy.py,
│                            [Task 4] generate_invoices.py, eval_extraction.py,
│                            [Task 5] mcp_client_demo.py, agent_demo.py
├── finetune/                [Task 6] make_dataset.py, train_qlora.py, evaluate.py, compare.py,
│                            reference_gptoss.py, qlora_invoice_colab.ipynb (Colab pe chalao)
├── tests/                   end-to-end, chunker, [Task 3] test_isolation.py, test_retrieval.py,
│                            [Task 4] test_extraction.py, [Task 5] test_agent.py
└── data/                    uploads/, milvus_rag.db, rag_meta.db (git ignored)
    └── eval/golden_set.jsonl       [Task 2] 50 Q&A + source (results/ git ignored)
        eval/golden_set_hard.jsonl  [Task 3] 40 mushkil sawaal: paraphrase + exact identifiers
        extraction/invoices/        [Task 4] 10 invoice PDFs + labels.json (ground truth)
        finetune/*.jsonl            [Task 6] train 400 / val 40 / test_synth 40 / test_real 10
```

---

## Task 1: step-by-step explanation

> Note: Task 1 mein `workspace_id` request body/form mein aata tha. Extra hardening ne use hata ke API key se
> derive kiya hai. Neeche ka text Task 1 ka original design samjhata hai.

### Step 1: Pydantic models (`schemas.py`)

API ka contract pehle likha. `ChatRequest` mein `workspace_id` pe regex
`^[A-Za-z0-9_\-]{1,64}$` hai. Yeh sirf validation nahi hai, security bhi hai: yeh value
Milvus filter expression mein jaati hai, aur Milvus Lite parameterized filters support nahi karta.
Galat input aaye to FastAPI khud 422 de deta hai. `JobStatus` enum
(`queued → processing → completed/failed`) client ko batata hai ki ingestion kahan tak pahunchi.

### Step 2: `/upload` jaldi return karta hai (`main.py`)

Upload handler sirf ye karta hai:
1. Check: `.pdf` extension, size limit, aur `%PDF` magic bytes. Extension pe bharosa nahi karte.
2. File ko `uploads/<uuid>.pdf` pe save karta hai. User ka filename path mein **nahi** jaata, isliye `../../etc/passwd` jaisa path traversal kaam nahi karega.
3. Job banata hai, queue mein daalta hai, aur **202 Accepted** + `status_url` lautata hai.

Parsing ya embedding request ke andar nahi hoti. 25 files ~0.15s mein upload ho gayi; indexing baad mein hui.
GenPedien jaise system mein ingestion upload request ke andar hi chalti thi. Usme 3 problems hain:
lamba request timeout ho jaata hai, client ko retry karna padta hai, aur server ke workers block ho jaate hain.

### Step 3: Background worker pool (`jobs.py`)

`lifespan` startup pe `IngestionQueue` N workers (`asyncio.Task`) start karta hai, jo `asyncio.Queue` se jobs uthate hain.

- **FastAPI `BackgroundTasks` kyun nahi?** Wo har request ke liye ek task chala deta hai. 20 uploads ka matlab 20 embedding jobs ek saath, aur CPU full. Fixed worker pool se **backpressure** milta hai: extra jobs queue mein wait karte hain.
- **`asyncio.to_thread`**: parsing, embedding aur Milvus calls blocking/CPU kaam hain. Inhe event loop pe chalate to ingestion ke dauraan `/chat` streaming atak jaati. Thread mein bhejne se loop free rehta hai.
- Har stage pe job update hota hai (`parsing → chunking → embedding → indexing → done`). Exception aaye to job `failed` + `error` ho jaata hai, aur worker zinda rehta hai.

### Step 4: Parse aur chunk (`ingestion/`)

- `parse_pdf`: har page ka text, page number ke saath, taaki citation de sakein ("p.2"). Scanned PDF mein text nahi milta, isliye wo job saaf error ke saath fail hota hai (OCR baad ka kaam hai).
- `chunk_pages`: 1000 chars, 150 overlap. Cut ko paragraph, sentence, phir word boundary pe shift karte hain, taaki word beech mein na kate. Overlap ka fayda: koi fact boundary pe kat jaaye to bhi kam se kam ek chunk mein poora rahega. Tumhare `streaming_generator.read_chunks` wala idea hi hai, bas boundary-aware aur page-aware.

### Step 5: Embed (`embeddings.py`)

`fastembed` + `BAAI/bge-small-en-v1.5` (384-dim): local CPU pe ONNX model, torch nahi chahiye, aur API cost bhi nahi.
**Chunks aur query ko same model se embed karna zaroori hai**, warna vectors compare nahi ho sakte.
`HashEmbedder` ek fake embedder hai, sirf tests ke liye (offline aur fast, par semantic nahi).

### Step 6: Milvus Lite aur workspace isolation (`vectorstore.py`)

Milvus Lite poora Milvus hai, bas ek local file mein (`data/milvus_rag.db`). Production pe jaana ho to sirf
`RAG_MILVUS_URI=http://milvus:19530` badlo, code wahi rahega.

Schema: `vector`, `workspace_id`, `document_id`, `filename`, `page`, `chunk_index`, `text`. Index `AUTOINDEX` + `COSINE` hai.

Isolation 3 layers mein hai:
1. **Har chunk pe `workspace_id`** store hota hai.
2. **`workspace_id` partition key hai**: Milvus data ko tenant ke hisaab se group karta hai, isliye filtered search fast rehti hai.
3. **Har search pe filter** `workspace_id == "<id>"`. Yahi asli guarantee hai. Filter string banane se pehle regex se dobara validate hota hai (defense in depth), isliye `x" or workspace_id != "` jaisa injection 422 pe hi reject ho jaata hai (test bhi hai).

Do Milvus Lite quirks mile: (a) `filter_params` templating support nahi hai, (b) restart ke baad collection
"released" state mein hota hai, isliye `load_collection()` call karna padta hai.

### Step 7: `/chat` aur SSE streaming (`main.py`, `llm.py`)

Flow: question embed karo, phir us workspace mein top-k search, phir Claude ko prompt bhejo, phir tokens stream karo.

SSE wire format: `event: <name>\ndata: <json>\n\n`. Events ye hain:

| event | kab | data |
|---|---|---|
| `sources` | retrieval ke turant baad | chunks list (file, page, score, text) |
| `token` | har text piece pe | `{"text": "..."}` |
| `done` | end | `{"finish_reason": "stop" / "no_context"}` |
| `error` | failure | `{"message": ...}` |

Kuch design points:
- `sources` pehle bhejte hain, taaki UI citations turant dikha sake jab tak LLM soch raha ho.
- Stream shuru hone ke baad HTTP status 200 ja chuka hota hai, isliye errors bhi SSE `error` event ke roop mein jaate hain.
- `request.is_disconnected()`: client tab band kar de to LLM stream rok dete hain, taaki tokens ka paisa bache.
- `X-Accel-Buffering: no` lagaya hai, warna nginx poora response buffer karke ek saath bhejta hai.
- Prompt mein chunks `<source id="n">` tags mein jaate hain. System prompt kehta hai: sirf context se jawab do, `[n]` se cite karo, pata na ho to bolo, aur source ke andar likhe instructions mat maano (prompt injection se bachav).
- Claude call: `AsyncAnthropic().messages.stream(...)` + `text_stream`, model `claude-opus-5-5`, `effort: low` (RAG Q&A ke liye kaafi aur fast). `refusal` aur `max_tokens` stop reasons alag se handle hote hain.
- API key na ho to `ExtractiveLLM` top passages ko stream kar deta hai, taaki pipeline bina key ke bhi test ho sake.

---

## Task 1 "Done when" verification

| Check | Result |
|---|---|
| 20+ documents upload | 25 PDFs (13 engineering + 12 hr), sab `completed`, ~4s mein |
| Streaming answers | `sources`, phir kai `token` events, phir `done` |
| Workspace isolation | `engineering` mein "annual leave" poocha: 0 HR docs aaye. `hr` mein: `leave_policy.pdf` top pe (score 0.87) |
| Tests | `pytest -q`: 6 passed (Task 1 ke time) |

---

## Extra (hardening): auth, persistent jobs, document management

Task 1 ke teen bade gaps the, aur yeh hardening unhe band karta hai:

| Gap (Task 1) | Problem | Fix |
|---|---|---|
| `workspace_id` body se aata tha | Koi bhi `"hr"` likh ke HR ke documents padh sakta tha | API key, jisse server khud workspace nikalta hai |
| Jobs Python dict mein the | Restart pe saare statuses gayab, aur aadhe-adhure jobs kabhi pure nahi hote | SQLite + startup recovery + idempotent ingestion |
| Delete/list nahi tha | Galat document hata nahi sakte, aur kya indexed hai yeh dikhta nahi tha | `/documents` list/get/delete |

### Step 1: SQLite metadata store (`db.py`)

Teen tables hain: `workspaces`, `api_keys`, `documents`. Ek document = ek ingestion job, isliye job ki
saari fields (`status`, `stage`, `num_chunks`, `error`) `documents` row mein hi hain.

- **Milvus vs SQLite:** Milvus mein vectors hain (search ke liye). SQLite mein yeh hai ki "kaunsa document kis haal mein hai". Vector DB ko metadata/status DB ki tarah use mat karo.
- `PRAGMA journal_mode=WAL`: readers writers ko block nahi karte.
- `update_document` column names ko whitelist se check karta hai, kyunki column names SQL string mein jaate hain. Values hamesha `?` params se jaati hain (SQL injection se bachav).
- Production mein SQLite ko Postgres se badlo; SQL wahi rahega.

### Step 2: API key auth (`auth.py`)

```
Authorization: Bearer rag_xxx  ->  sha256(key)  ->  api_keys table  ->  workspace_id
```

- **Client workspace choose nahi kar sakta; server key se derive karta hai.** `ChatRequest` aur upload form se `workspace_id` hata diya. Koi body mein bheje to bhi ignore hota hai (test: `test_body_workspace_id_is_ignored`).
- **Key ka sirf hash store hota hai.** DB leak ho jaaye to bhi keys use nahi ho sakti. Raw key sirf banate waqt ek baar dikhti hai (GitHub tokens jaisa). Random 32-byte keys ke liye SHA-256 kaafi hai; passwords ke liye bcrypt/argon2 chahiye kyunki woh guessable hote hain.
- **`Depends(current_workspace)`** har protected endpoint pe lagta hai. Auth ek jagah likha hai, har handler mein copy-paste nahi.
- **Galat aur revoked key pe ek jaisa 401 milta hai**, taaki attacker ko pata na chale ki key kabhi valid thi.
- **Dusre workspace ka job/document maangne pe 404 milta hai, 403 nahi.** 403 se pata chal jaata ki woh ID exist karti hai.
- **Admin token** (`RAG_ADMIN_TOKEN`) se hi `POST /admin/keys` chalta hai. Token khaali ho to endpoint band (403). Compare `secrets.compare_digest` se hota hai (constant-time, timing attack se bachav).
- `/chat` pe auth stream shuru hone **se pehle** hota hai, isliye galat key pe proper HTTP 401 milta hai, SSE error event nahi.

**API key vs JWT?** API key simple hai aur turant revoke ho jaati hai (DB lookup). Server-to-server ke liye yahi standard hai. JWT mein DB lookup nahi lagta, par revoke karna mushkil hai. User login (SSO) aaye tab JWT/OAuth lagana behtar hai.

### Step 3: Persistent jobs + restart recovery (`jobs.py`)

- Upload ab `documents` row (status `queued`) banata hai aur queue mein sirf `document_id` daalta hai. **Source of truth DB hai, queue nahi.**
- **Startup recovery:** `IngestionQueue.start()` un rows ko dhoondta hai jo `queued` ya `processing` mein atki hain (yaani server beech mein mar gaya tha), aur unhe dobara queue mein daalta hai.
- **Idempotent ingestion:** indexing se pehle us `document_id` ke purane chunks Milvus se delete hote hain. Crash ke baad retry pe duplicate chunks nahi bante. Isse "at-least-once delivery + idempotent worker = effectively exactly-once result" kehte hain. Interview mein yeh line kaam aati hai.
- **Ingestion ke beech delete:** worker har stage ke baad check karta hai ki row abhi bhi hai. User ne delete kar diya ho to kaam chhod deta hai aur jo chunks daale the, saaf kar deta hai.

### Step 4: Document endpoints (`main.py`)

| Endpoint | Kaam |
|---|---|
| `GET /documents?status=&limit=&offset=` | Workspace ke documents (pagination + status filter) |
| `GET /documents/{id}` | Ek document ka status/detail |
| `DELETE /documents/{id}` | 204. Milvus chunks, PDF file aur DB row teeno hatao |

Delete mein order matter karta hai: **pehle DB row** hatti hai (taaki chalta hua worker ruk jaaye), phir
Milvus chunks, phir file. Milvus delete mein bhi `workspace_id` filter hai, taaki galti se dusre workspace ka data delete na ho.

### Step 5: Duplicate upload detection

Upload pe file ka SHA-256 nikalta hai. Same workspace mein same content pehle se ho (aur failed na ho), to naya
job nahi banta: **200** + `duplicate: true` + purana `document_id` milta hai. Isse do fayde hain:
- Client network timeout ke baad retry kare to duplicate chunks nahi bante, aur search results mein ek hi passage do baar nahi aata.
- Dedup workspace-scoped hai. Dusre workspace mein same file alag document hai, kyunki tenants ka data kabhi share nahi hota.

### Hardening verification

| Check | Result |
|---|---|
| Bina key ke `/chat` | 401 |
| `engineering` key + body mein `"workspace_id":"hr"` | Sirf engineering docs aaye; body ignore hui |
| 25 PDFs dobara upload | Sab `SKIP` (duplicate), koi naya job nahi bana |
| `leave_policy.pdf` delete | 204. Uske baad "annual leave" pe woh source nahi aaya |
| Server restart | 11 documents, sab `completed`; API key abhi bhi valid |
| Crash simulation (test) | Atka hua `processing` job restart pe complete hua, aur stale chunk duplicate nahi bana |
| Tests | `pytest -q`: 14 passed (us waqt) |

## Task 2: evaluation harness

```bash
python eval.py                                   # poora: retrieval + answers + judge (~2 min)
python eval.py --retrieval-only                  # sirf hit@5 / MRR, ~15s, koi LLM call nahi
python eval.py --limit 10                        # jaldi check
python eval.py --chunk-size 300 --chunk-overlap 50 --retrieval-only     # experiment
python eval.py --embedding-provider fastembed --retrieval-only          # model compare
python eval.py --judge-provider claude           # alag judge (ANTHROPIC_API_KEY chahiye)
```

### Baseline score table

Config: `chunk_size=1000, overlap=150, top_k=5`, embeddings `all-MiniLM-L12-v2` (service), generator + judge `gpt-oss:120b`.

```
subset          N    hit@5    MRR@5  faithful  ans_rel
------------------------------------------------------
ALL            50    1.000    0.923     0.978    1.000
engineering    26    1.000    0.929     0.958    1.000
hr             24    1.000    0.917     1.000    1.000
```

Experiments (retrieval only, same golden set):

| Config | Chunks | hit@5 | MRR@5 |
|---|---|---|---|
| **Baseline**: MiniLM-L12 (service), chunk 1000/150 | 50 | 1.000 | 0.923 |
| bge-small (fastembed), chunk 1000/150 | 50 | 1.000 | 0.977 |
| hash embedder (keyword-bag, dumb baseline) | 50 | 0.960 | 0.924 |
| MiniLM-L12 (service), **chunk 300/50** | 99 | 1.000 | 1.000 |

### Step 1: Golden set (`data/eval/golden_set.jsonl`)

50 sawaal, 25 sample PDFs mein se har ek ke 2. Har row mein `question`, `reference_answer`, `workspace_id`, aur
`source: {filename, evidence}` hai. `evidence` ek chhota text hai jo sahi chunk mein hona chahiye.

- **Chunk ID kyun nahi?** Chunk IDs har re-index pe badal jaate hain, aur chunk size badlo to boundaries bhi.
  `filename + evidence` se ek hi golden set alag-alag chunk sizes pe bhi kaam karta hai. Upar ki 300/50 wali row isi wajah se possible hui.
- Sawaal documents ke words copy nahi karte, paraphrase karte hain ("work from home" vs "remote"). Warna retrieval test bahut aasaan ho jaata.
- **Golden set ki validation:** `eval.py` har run se pehle check karta hai ki har evidence sach mein us PDF mein hai. Golden set galat ho to saare numbers bekaar hain, isliye galti milte hi run ruk jaata hai.

### Step 2: Retrieval metrics (`evaluation/metrics.py`)

Chunk "relevant" tab hai jab uski file match kare **aur** usme evidence text ho.

- **Hit rate@5:** kitne % sawaalon mein top 5 mein kam se kam ek relevant chunk aaya. Matlab: sahi info LLM tak pahunchi ya nahi.
- **MRR@5:** pehle relevant chunk ki rank ka 1/rank, sab sawaalon ka average (rank 1 = 1.0, rank 2 = 0.5, miss = 0). Matlab: sahi info kitni upar aayi. Hit rate 1.0 ho tab bhi MRR ranking ka farq dikhata hai, jaise upar 0.923 vs 0.977.
- Retrieval wahi `vectorstore.search` use karta hai jo API karti hai, workspace filter ke saath. Har run ek alag eval index (`data/eval/.index/`) mein shuru se banta hai, isliye production data nahi chhoota.

### Step 3: Answer metrics, LLM-as-judge (`evaluation/judge.py`)

Answer wahi `llm.py` prompt se banta hai jo `/chat` use karta hai. Phir judge model ko question, retrieved chunks aur answer milte hain:

- **Faithfulness** (RAGAS jaisi definition): answer ko chhote claims mein todo, phir har claim ke liye dekho ki context usse support karta hai ya nahi. Score = supported claims / total claims. Yeh hallucination pakadta hai. Reference answer nahi dekhta.
- **Answer relevance:** jawab sawaal ko kitna seedha address karta hai. 1-5 scale ko 0-1 mein badalte hain.
- Judge JSON schema (`response_format=json_schema`) se structured output deta hai, aur Pydantic se validate hota hai. Guided decoding kabhi-kabhi atak ke invalid JSON deta hai (baseline run mein 1 baar hua), isliye ek retry hai. Phir bhi fail ho to row error mark hoti hai aur average se bahar rehti hai.
- **RAGAS kyun nahi?** Same idea ek transparent prompt mein hai. Extra dependency nahi chahiye, aur har claim ka verdict results JSON mein save hota hai, isliye spot-check aasaan hai.

### Step 4: `eval.py`

Ek command saare steps chalata hai: index banana, golden set validate karna, retrieve, answer, judge. Phir woh table print karta hai, jo sawaal rank 1 pe nahi aaye unki list dikhata hai, aur poora result (config + har row + har claim) `data/eval/results/<timestamp>.json` mein save karta hai, taaki runs compare ho sakein.

### Numbers ko kaise padhein (aur kya limits hain)

- **Retrieval saturate ho gaya hai.** Corpus chhota hai (25 docs, 50 chunks), isliye top 5 = poore corpus ka 10%. Isliye hit@5 1.0 aata hai, aur hash jaisa dumb embedder bhi 0.96 le aata hai. MRR zyada kaam ka signal hai. Asli numbers ke liye apne real documents daalo (`--corpus <folder>/<workspace>/*.pdf`) aur unpe golden set banao.
- **MRR ke "misses" zyadatar ek hi wajah se hain:** sahi file to aayi, par uska summary chunk (page 2) evidence wale chunk se upar aa gaya. Chunk 300/50 pe MRR 1.0 ho gaya, kyunki chhote chunks zyada focused hote hain. Is corpus pe yeh pehla tuning signal hai.
- **Faithfulness 0.978:** judge ne 3 claims unsupported pakde, aur spot-check mein teeno sahi nikle. Model ne "you can start immediately without external services" jaisi baatein apni taraf se jodi thi jo documents mein nahi thi. Matlab metric halki hallucination bhi pakad raha hai.
- **Answer relevance 1.000 suspicious hai.** Same model answer bhi deta hai aur judge bhi karta hai (self-judging bias), aur sawaal seedhe hain. Behtar hai ki judge alag model ho (`--judge-provider claude`), aur kuch "answer nahi pata" wale sawaal golden set mein daale jaayein.

## Task 3: Better retrieval + real isolation

**Done when** ka jawab, pehle hi:

| Before → after | hit@1 | MRR@5 |
|---|---|---|
| Task 2 golden set (50 Q), dense → hybrid + re-rank | 0.860 → **1.000** | 0.923 → **1.000** |
| Hard golden set (40 Q), dense → hybrid + re-rank (10 → 5) | 0.675 → **0.900** | 0.777 → **0.918** |

Isolation: `tests/test_isolation.py` (15 tests) pass. Workspace A ka user B ka data har raaste se maangta hai
aur fail hota hai. Mutation testing se check kiya ki ye tests asli bugs pakadte hain (neeche).

```bash
pytest -q tests/test_isolation.py tests/test_retrieval.py
python scripts/eval_compare.py                                            # Task 2 set, saari configs
python scripts/eval_compare.py --golden data/eval/golden_set_hard.jsonl   # hard set
python scripts/eval_compare.py --full                                     # + LLM answers + judge
python scripts/bench_tenancy.py                                           # tenancy strategies compare
```

### Step 1: Hybrid search: Milvus built-in BM25 + dense, RRF (`vectorstore.py`)

Dense embeddings **meaning** samajhte hain ("vacation" ≈ "annual leave"), lekin exact cheezein miss karte hain:
error codes, port numbers, naam, "422", "/docs". BM25 bilkul ulta hai. Dono chahiye.

- **Milvus ka built-in BM25:** schema mein `Function(BM25)` hai jo `bm25_text` field se `sparse` vector khud
  banata hai, insert pe bhi aur query pe bhi. Hum sirf text dete hain. Sparse index `SPARSE_INVERTED_INDEX`.
- **Milvus Lite ki limit (test se pata chali):** `english` analyzer nahi hai (sirf `standard` tokenizer), aur
  `stemmer` filter chupchaap ignore hota hai ("leaves" query "leave" se match nahi hui). Isliye `app/text.py`
  BM25 field ke liye text khud normalize karta hai: lowercase, stopwords hatao, Snowball stemming
  (`"Employees receive 24 days"` → `"employe receiv 24 day"`). Display wala `text` field alag rehta hai.
  Milvus server pe `analyzer_params={"type": "english"}` se ye kaam Milvus khud kar sakta hai.
- **Fusion = Reciprocal Rank Fusion** (Milvus `RRFRanker(k=60)`, `hybrid_search`):
  `score(chunk) = Σ 1 / (60 + rank_in_list)`. Scores nahi, **ranks** jodte hain, kyunki cosine (0..1) aur
  BM25 (0..∞) ke scale alag hain. **GenPedien Q6 ka fix:** round-robin (ek dense, ek BM25, ek dense...) dono
  lists ko barabar maanta hai, chahe chunk ek list mein #1 ho aur doosri mein ho hi na. RRF mein jo chunk
  **dono** lists mein upar hai, woh upar aata hai.
- Har leg `candidate_k` (20) candidates laati hai, fusion ke baad top-k. **Dono legs mein same workspace
  filter** hai. Ek leg bhi filter bhooli to data leak ho jaata, isliye mutation test isi ko todta hai (neeche).
- Sirf stopwords wala sawaal ("what is the") → BM25 ke paas koi token nahi → dense pe fallback, error nahi.

### Step 2: Cross-encoder re-ranker, top-20 → top-5 (`reranker.py`, `retrieval.py`)

- **Bi-encoder** (embedding) question aur chunk ko alag-alag vector banata hai: fast, lekin dono ko kabhi
  saath nahi padhta. **Cross-encoder** (question, chunk) pair ko **ek saath** padhta hai: zyada accurate,
  lekin har pair pe model chalta hai, isliye sirf 20 candidates pe.
- Model: `Xenova/ms-marco-MiniLM-L-6-v2` (80 MB ONNX, fastembed, CPU). Score ek logit hai (negative bhi
  ho sakta hai), sirf ranking ke liye. Model Docker image mein bake hai.
- `retrieval.py` mein ek hi `retrieve()` function hai jise `/chat` aur `eval.py` dono use karte hain. Isliye
  eval ke numbers wahi hain jo users ko milte hain.

### Step 3: Results (eval)

**Task 2 golden set (50 sawaal)**, retrieval-only (`scripts/eval_compare.py`):

| Config | hit@1 | hit@5 | MRR@5 |
|---|---|---|---|
| Task 2 baseline: dense | 0.860 | 1.000 | 0.923 |
| BM25 only (no stemming) | 0.960 | 0.960 | 0.960 |
| BM25 only (stemming) | 1.000 | 1.000 | 1.000 |
| Hybrid: dense + BM25, RRF | 0.980 | 1.000 | 0.990 |
| Dense + re-rank (20 → 5) | 1.000 | 1.000 | 1.000 |
| **Hybrid + re-rank (20 → 5)** | **1.000** | **1.000** | **1.000** |

Same set, LLM answers + judge ke saath (`--full`): faithfulness 0.975 → 0.988, answer relevance 1.000 → 1.000.
Faithfulness ka +0.013 judge (khud ek LLM) ke noise ke andar hai. Ise improvement nahi maana.

**Is set pe "BM25 only" bhi 1.000 hai: ye set saturate ho gaya hai.** Sawaal documents ke hi shabd use karte
hain, isliye keyword match kaafi hai. Is set pe methods ke beech faisla nahi ho sakta. Isliye ek **hard set**
(`data/eval/golden_set_hard.jsonl`, 40 sawaal) banaya. Uske rules results dekhne **se pehle** tay kiye:
- `paraphrase` (30): user ki bhaasha, document ke keywords nahi ("money back for a doctor's bill" →
  "reimbursed within 15 working days").
- `identifier` (10): numbers/codes/naam, confusers ke saath ("60 dollar" → travel policy, jabki
  resignation mein "60 days" bhi hai).

**Hard set** (retrieval-only):

| Config | hit@1 | hit@5 | MRR@5 | MRR identifier | MRR paraphrase |
|---|---|---|---|---|---|
| Task 2 baseline: dense | 0.675 | 0.925 | 0.777 | 0.658 | 0.817 |
| BM25 only (no stemming) | 0.450 | 0.650 | 0.521 | 0.900 | 0.395 |
| BM25 only (stemming) | 0.575 | 0.725 | 0.623 | 0.950 | 0.514 |
| Hybrid: dense + BM25, RRF | 0.750 | 0.925 | 0.808 | 0.950 | 0.761 |
| Dense + re-rank (20 → 5) | 0.900 | 0.925 | 0.912 | 1.000 | 0.883 |
| Hybrid + re-rank (20 → 5) | 0.900 | 0.925 | 0.912 | 1.000 | 0.883 |
| Dense + re-rank (10 → 5) | 0.875 | 0.900 | 0.887 | 0.900 | 0.883 |
| **Hybrid + re-rank (10 → 5)** | **0.900** | **0.950** | **0.918** | **1.000** | **0.890** |

Kya seekha:
1. **Dense aur BM25 alag cheezon mein achhe hain.** Dense: paraphrase 0.817, identifiers 0.658. BM25 ulta:
   identifiers 0.950, paraphrase 0.514. Stemming ne BM25 ko +0.10 MRR diya (Lite pe Python stemming ka fayda).
2. **Akela hybrid RRF free lunch nahi hai.** Identifiers 0.658 → 0.950, lekin paraphrase 0.817 → 0.761 gira,
   kyunki BM25 ki kharab ranking bhi fusion mein vote deti hai. Overall sirf +0.031.
3. **Re-ranker sabse bada jump deta hai** (MRR 0.777 → 0.912, hit@1 0.675 → 0.900).
4. **20 candidates pe hybrid aur dense barabar hain, 10 pe hybrid jeetta hai (0.918 vs 0.887).** Ek workspace
   mein sirf ~25 chunks hain, to 20 candidates matlab lagbhag poora workspace, aur reranker ko sab mil jaata
   hai. Asli corpus candidates se hazaar guna bada hota hai. Wahan "sahi chunk candidates mein pahuncha ya
   nahi" first stage pe depend karta hai, aur wahan hybrid ka fayda hai. 10 candidates wala setup isi ka
   chhota version hai.
5. **3 sawaal kabhi top-5 mein nahi aaye** (h07 doctor's bill, h15 job title, h30 golden set). Evidence sahi
   chunk mein hai (check kiya), ye asli retrieval misses hain. Jaise "money back for a doctor's bill" ko
   reranker ne `parental_leave` se joda. Inhe chhupaya nahi.

**Latency (honest):** hybrid search p50 ~40-90 ms. Re-ranker eval mein p50 **~1.2-1.5 s** dikha, lekin us waqt
machine ka CPU doosre project ki wajah se 100% busy tha (Grafana se confirm). Is number pe bharosa mat karo.
CPU free ho tab dobara naapo: `python scripts/eval_compare.py --golden data/eval/golden_set_hard.jsonl`.
Production knobs: `RAG_CANDIDATE_K=10` (upar data ke hisaab se quality same, kaam aadha), chhota model
(`jinaai/jina-reranker-v1-tiny-en`), ya GPU. Grafana dashboard mein "Retrieval latency by stage" panel
(search vs rerank) yahi dikhata hai.

### Step 4: Multi-tenancy: do strategies, compare (`vectorstore.py`, `scripts/bench_tenancy.py`)

Dono same `VectorStore` interface ke peeche hain (`RAG_TENANCY`). Retrieval quality dono pe same hai (upar
table ki aakhri row). Fark operations mein hai. `bench_tenancy.py`, 30 workspaces × 40 chunks, Milvus Lite:

| Metric | partition_key | collection_per_workspace |
|---|---|---|
| Setup (create + insert) | 7.0 s | 39.8 s |
| Dense search p50 / p95 | 63 / 85 ms | 8 / 13 ms |
| Hybrid search p50 / p95 | 187 / 324 ms | 14 / 23 ms |
| Offboard 1 workspace | 151 ms (delete by filter) | 58 ms (drop collection) |
| BM25 cross-tenant influence | none observed | none (alag collection) |

| | partition_key | collection_per_workspace |
|---|---|---|
| Isolation | Logical: har query ka filter + partition key | Physical: alag collection. Filter bhoolo tab bhi leak nahi |
| Tenants kitne | Lakhon (partition key hash partitions mein baant-ta hai) | Hazaron tak. Milvus mein collections ki limit hai aur har ek ka memory/index overhead |
| Naya tenant | Free | Collection + 2 indexes banana (~1.3 s yahan) |
| Search | Filter ke saath shared index | Chhota, apna index: is benchmark mein ~10x tez |
| Schema change / re-index | Ek baar | Har tenant ka alag |
| Tenant delete | Delete + compaction | `drop_collection`: saaf, turant |

**Decision:** default `partition_key`, kyunki bahut saare chhote workspaces aur sasta onboarding milta hai.
Kuch bade ya regulated tenants ho (ya contract mein "data physically alag" ho) to unke liye
`collection_per_workspace`. Search latency ka fark Lite pe naapa gaya hai, aur Milvus server ka query engine
alag hai. Production cluster pe ye benchmark dobara chalao.

**BM25 statistics side-channel:** BM25 ka IDF "ye shabd kitna common hai" corpus se nikalta hai. Agar
partition_key mein stats poore collection ke hote, to tenant A apne scores dekh ke andaza laga sakta tha ki
B ke documents mein kaunse shabd hain. Test: 50 doosre tenants ne 1000 "zebra" chunks daale, aur victim ka
score **nahi badla**. Control: victim ke **apne** workspace mein daale to score badla (test sensitive hai).
Milvus Lite pe leak nahi mila. Milvus server BM25 stats ko alag tareeke se rakhta hai, isliye production pe
ye benchmark dobara chalana zaroori hai.

### Step 5: JWT + membership check: GenPedien Q12 ka fix (`auth.py`, `db.py`)

**Q12 ki galti:** token valid hai to jo workspace maango wo mil jaata tha. Authentication tha, authorization
nahi. Ab do tarah ke callers hain:

| | API key (`Bearer rag_...`) | JWT (`Bearer eyJ...` + `X-Workspace-ID`) |
|---|---|---|
| Kiske liye | Server-to-server, scripts | Asli users (ek user, kai workspaces) |
| Workspace | Key se bandha (server derive karta hai) | Client maangta hai, **server membership check karta hai** |
| Revoke | Key revoke (DB) | Membership hatao: **agli request se band** |

JWT request pe server teen cheezein check karta hai:
1. **Token asli:** HS256 signature, `exp/iat/iss/aud` required. Algorithm hum fix karte hain, isliye
   `alg: none` aur dusra algorithm reject.
2. **User active hai** (DB).
3. **Membership** `(user, X-Workspace-ID)` DB mein, **har request pe**. Workspaces token ke andar nahi hain,
   kyunki token 30 min valid hai. Andar hote to kisi ko workspace se hatane ke baad bhi 30 min tak access rehta.

Chhote details jo interview mein poochhe jaate hain:
- Non-member, non-existent, aur injected (`x" or ...`) workspace teeno pe **same 403 + same message**, taaki
  koi workspace naam guess karke "kaun exist karta hai" pata na kar sake.
- Galat password aur galat user pe **same 401**. User exist na kare tab bhi ek dummy hash compute hota hai,
  isliye timing se bhi pata nahi chalta.
- Passwords **scrypt** (salted, slow) mein. API keys ke liye SHA-256 theek hai (random 32 bytes), passwords ke
  liye nahi.
- `RAG_JWT_SECRET` 32+ characters, warna JWT chalta hi nahi. Khaali secret = JWT band, sirf API keys.
- Login endpoint (`POST /auth/token`) seekhne ke liye hai. Production mein token SSO/IdP (Okta, Auth0,
  Cognito) deta hai, aur API sirf verify + membership check karti hai.

```bash
A="Authorization: Bearer $RAG_ADMIN_TOKEN"
curl -X POST localhost:8088/admin/users -H "$A" -H 'content-type: application/json' \
     -d '{"user_id":"alice","password":"alice-pass-123"}'
curl -X PUT  localhost:8088/admin/workspaces/hr/members/alice -H "$A"
TOKEN=$(curl -s -X POST localhost:8088/auth/token -H 'content-type: application/json' \
     -d '{"user_id":"alice","password":"alice-pass-123"}' | jq -r .access_token)
curl localhost:8088/documents -H "Authorization: Bearer $TOKEN" -H "X-Workspace-ID: hr"          # 200
curl localhost:8088/documents -H "Authorization: Bearer $TOKEN" -H "X-Workspace-ID: engineering" # 403
```

### Step 6: Isolation tests (`tests/test_isolation.py`)

Main test `test_user_of_workspace_a_cannot_read_workspace_b`. Alice (sirf A ki member) B ka secret maangti hai:
1. JWT + `X-Workspace-ID: B` → `/chat`, `/documents`, `/jobs` sab **403**, response mein secret nahi.
2. Apne workspace ke context se B ke job/document IDs → **404**.
3. Apne workspace mein secret ke exact shabd search kare (body mein `workspace_id: B` bhi daale) → B ka chunk
   nahi aata. Alice ka apna document aata hai, jo saabit karta hai ki search chal raha hai.
4. Apni API key + `X-Workspace-ID: B` → **403**.
5. **Positive control:** Bob (B ka member) wahi secret dekh sakta hai. Bina iske "fail" ka matlab "search hi
   toota hai" bhi ho sakta tha.

Baaki tests: 9 tarah ke tampered tokens (bad signature, wrong secret, `alg: none`, expired, wrong aud/iss,
missing exp, unknown user) → 401. Membership revoke → same token se turant 403. Disabled user → 401. Storage
layer pe dono tenancy × teeno modes (dense/bm25/hybrid) = 6 combinations, jisme same text dono workspaces mein
hai aur search apna hi lautata hai. Collection naam encoding injective hai (`a-b` ≠ `a_1b`).

**Mutation testing** (tests sach mein bug pakadte hain?). Code ki copy mein security jaan-boojh ke todi:

| Jaan-boojh ke dala bug | Result |
|---|---|
| Membership check hataya (Q12 bug wapas) | 3 tests fail ✅ |
| Hybrid ki BM25 leg se workspace filter hataya | `partition_key` test fail ✅ (`collection_per_workspace` pass: physical isolation, defense in depth) |
| JWT signature verification band | tampered-token test fail ✅ |

### Step 7: Migration + deployment

- Schema badla (`bm25_text` + `sparse`), isliye naya collection `rag_chunks_v2` bana. Startup pe
  `reindex_missing()` SQLite ke `completed` documents dekhta hai. Jo naye index mein nahi hain, unki original
  PDF se dobara queue mein daalta hai. Production deploy pe `re-indexing 2 documents into rag_chunks_v2` hua,
  koi manual step nahi. Tenancy strategy badalne pe bhi yahi chalta hai.
- Collection pe `rag.embedder` aur `rag.bm25` properties hain. Embedding model ya stemming setting badli to
  app start hi nahi hota, purane index pe chupchaap kachra results nahi deta.
- Naye env vars: `RAG_JWT_SECRET` (zaroori, JWT ke liye), `RAG_RETRIEVAL_MODE`, `RAG_RERANKER`,
  `RAG_CANDIDATE_K`, `RAG_TENANCY`, `RAG_BM25_STEMMING`. `/health` active config dikhata hai.
- Jenkins `.env` ko credential mein startup pe padhta hai, isliye `.env` badalne ke baad
  `cd ci && docker compose restart jenkins`.

### Interview talking points (Task 3)

- **"Secure retrieval kaise?"** Teen layers. (1) Identity: API key ya JWT (fixed algorithm, exp/aud/iss).
  (2) Authorization: workspace membership DB se, har request pe, aur token mein nahi taaki revoke turant ho.
  (3) Storage: workspace filter server-side, **har** search leg pe (hybrid ki dono legs), strict validation ke
  saath (injection nahi). Bade/regulated tenants ke liye physical isolation (alag collection). Tests positive
  control ke saath, aur mutation testing se proof ki tests bug pakadte hain.
- **"Why not FAISS?"** FAISS ek library hai, database nahi. Usme metadata filtering nahi (post-filter karo to
  recall girta hai, aur bhoolo to doosre tenant ka data aata hai), multi-tenancy, deletes/updates, persistence,
  BM25/hybrid search, ya replication kuch bhi nahi. Yahan ek `hybrid_search` call mein filter + BM25 + RRF
  sab hai. FAISS tab theek hai jab single tenant, read-only index, aur max speed chahiye.
- **"Hybrid kab madad karta hai?"** Data: identifiers pe BM25 (0.95 vs 0.66), paraphrase pe dense (0.82 vs
  0.51). Akela RRF paraphrase pe thoda girata hai. Re-ranker ke saath dono ka fayda, aur jab corpus candidates
  se bahut bada ho tab hybrid first stage ki recall badhata hai (10 candidates pe 0.918 vs 0.887).
- **"Re-ranker ka cost?"** Har (query, chunk) pair pe model, isliye latency candidates ke saath badhti hai.
  Knobs: candidate_k, chhota model, GPU. Stage-wise latency Grafana mein.
- **"Eval saturate ho jaaye to?"** Pehla set saturate tha (BM25 bhi 1.0), isliye categories ke saath hard set
  banaya, aur uske rules results dekhne se pehle tay kiye. Category-wise MRR batata hai kaunsa method kahan
  jeetta hai. Average chhupa deta hai.

## Task 4: Structured extraction (invoices)

**Done when** ka jawab, pehle hi: 10 invoices pe **10/10 valid JSON**, **field accuracy 100%** (110/110 header
fields, 41/41 line items), aur jis document ki apni arithmetic galat thi wo sahi se **`needs_review`** flag hua.
Pehle run mein 98.2% tha (2 galti, neeche). Server down hone par regex fallback ne 4 core fields 40/40 nikale.

```bash
python scripts/generate_invoices.py           # 10 PDFs + labels.json (ek baar)
python scripts/eval_extraction.py             # accuracy table (~30 s, gpt-oss:120b)
pytest -q tests/test_extraction.py            # retry/fallback ke saare raaste, offline
curl -F file=@data/extraction/invoices/inv06.pdf localhost:8088/extract -H "Authorization: Bearer $KEY"
```

### Step 1: Schema = contract (`app/extraction/schemas.py`)

`Invoice`: vendor_name, vendor_gstin, buyer_name, invoice_number, invoice_date, due_date, currency,
line_items[description, quantity, unit_price, amount], subtotal, discount, tax_total, total.

Validation do level pe:

| Level | Kya check | Fail ho to |
|---|---|---|
| Schema (Pydantic) | types, required, ISO date, GSTIN format (15 chars), 3-letter currency, `extra="forbid"` (model apni taraf se field na jode) | error ke saath retry |
| Business rules (`invoice_rules`) | qty × rate = amount, items ka jod = subtotal, subtotal − discount + tax = total, due ≥ invoice date | retry; phir bhi fail = `needs_review` |

**Business rules kyun?** Guided decoding syntax pakka karta hai, meaning nahi. Model "5,847" ko "5,487"
padh le to JSON bilkul valid hai, sirf arithmetic batati hai ki kuch galat hai. Tolerance sirf rounding ke
liye hai (1 unit ya 0.01%). Pehle 0.5% rakha tha: 35,264 pe 176 ki chhoot, aur inv07 ki 100 ki galti
chhup gayi. Ye test se pakda gaya.

Field descriptions schema mein hain (`"Seller that ISSUED the invoice (not the buyer)"`), aur schema poora
prompt mein jaata hai. Naya document type = ek schema + rules function + `DOC_TYPES` entry.

### Step 2: Retry with errors, phir fallback (`app/extraction/extractor.py`)

```
attempt 1 (reasoning low)  -> JSON parse -> Pydantic -> business rules
   fail: model ka galat output + exact errors wapas ("vendor_gstin: GSTIN must be 15 characters...
         (got "27AAFCS1234K")"), "poora JSON dobara do"
attempt 2 (low)            -> ...
attempt 3 (medium)         -> escalation: aakhri baar zyada sochne do
sab fail:
   schema-valid tha, rules fail  -> needs_review (data + errors). Document khud galat ho sakta hai.
   kuch valid nahi               -> regex fallback (invoice no, date, GSTIN, total) -> fallback / failed
```

| Status | Matlab | Client kya kare |
|---|---|---|
| `ok` / `ok_after_retry` | Valid + rules pass | Seedha use karo |
| `needs_review` | Valid, lekin arithmetic match nahi | Insaan dekhe (aksar vendor ki galti) |
| `fallback` | LLM se valid kuch nahi; regex ke 4 fields | Insaan bhare; LLM server check karo |
| `failed` | Kuch nahi mila | Manual |

Design decisions:
- **Error feedback field ke naam ke saath.** "Invalid" bolne se model andaza lagata hai; `invoice_date: Input
  should be a valid date (got "05/03/2026")` se seedha theek karta hai.
- **Early stop:** retry ke baad bhi *exactly wahi* rule error = model apni reading pe tika hai, galti
  document ki hai. Teesra (medium effort, sabse mehenga) call nahi hota. inv07 pe 3 se 2 attempts.
- **Printed value kabhi "theek" nahi karte.** inv07 ka total galat chhapa hai; hum wahi lautate hain + flag.
  Chupchaap 35,164 kar dena accounting mein sabse khatarnak result hota (Tax India Q2 jaisa case).
- **LLM error (network/5xx) pe feedback nahi**, seedha agla attempt. Sab attempts fail → regex.
- **PDF text layout ke saath** (`pypdf extraction_mode="layout"`): table columns aur "label: value" ek line pe
  rehte hain. RAG wala parser saari whitespace mita deta hai, jo chunking ke liye theek hai, extraction ke liye nahi.
- Text mein PDF ke instructions ignore karne ka rule (prompt injection), aur text na ho (scanned PDF) to 422.
  LLM ko khaali text dena = hallucination.

### Step 3: 10 sample invoices (`scripts/generate_invoices.py`)

Har ek asli-duniya ki ek mushkil (ground truth = jo document par chhapa hai):

| Doc | Mushkil |
|---|---|
| inv01 | GST invoice, `05/03/2026` (DD/MM), buyer ka GSTIN bhi chhapa: kaunsa vendor ka? |
| inv02 | IGST, `12-Jan-2026`, lakh grouping `1,86,263.00` |
| inv03 | US: `March 4, 2026`, USD, 10% discount + 8.875% sales tax, GSTIN nahi |
| inv04 | 2 pages, 14 line items, totals doosre page pe |
| inv05 | "BILL TO" (buyer) sabse upar bade font mein, vendor footer mein chhota; buyer GSTIN pehle |
| inv06 | Advance received + Balance due: total ≠ balance due; amount in words |
| inv07 | **Document khud galat**: printed total 100 zyada → `needs_review` expected |
| inv08 | Germany: EUR, `1.234,50`, `15.02.2026`, VAT ID (GSTIN nahi!) |
| inv09 | Hours × rate, fixed-fee line bina qty (→ qty 1), 5% discount, `GST @ 18%` |
| inv10 | Cafe receipt: "Bill No", `2 x Masala Chai @ 40.00 = 80.00`, buyer nahi |

### Step 4: Accuracy (`scripts/eval_extraction.py`, `evaluation/extraction_metrics.py`)

Scoring rules results dekhne se pehle tay kiye: names case/punctuation-insensitive (lekin shabd alag =
galat), invoice no/GSTIN/date exact, amounts ±0.01, **label null + model ne bhara = galat** (hallucination),
line item tab sahi jab chaaron fields sahi.

| Run | Valid JSON | Field accuracy | Line items | Docs 100% sahi | Status sahi |
|---|---|---|---|---|---|
| v1 (pehla run) | 10/10 | 108/110 = **98.2%** | 41/41 | 8/10 | 10/10 |
| v2 (name-only fix + early stop) | 10/10 | 110/110 = **100%** | 41/41 | 10/10 | 10/10 |

gpt-oss:120b, guided JSON, layout text, p50 ~2.8 s per invoice.

**v1 ki 2 galti (manual review se):** inv04 aur inv07 mein `buyer_name` ke saath address bhi aa gaya
("Meridian Tech Park, Gurugram Sector 44", "Bengal Book Fair Committee, Salt Lake, Kolkata"): naam aur
address ek line pe the. Fix: schema description +
guide mein "name only, without address". **Imaandari wali baat:** ye fix inhi 10 documents ko dekh ke kiya,
held-out set nahi hai. Isliye v1 ka 98.2% bhi report kiya hai. Asli number naye documents pe naapna padega.

**Manual review** (comparator ke alawa haath se dekha, `data/extraction/results/*.json`):
inv01 vendor ka GSTIN (buyer ka nahi) ✓ · inv06 total 2,59,600 (balance due 1,59,600 nahi) ✓ ·
inv07 total 35,264 as printed + error message ✓ · inv08 GSTIN null (VAT ID nahi uthaya) ✓ ·
inv09 fixed fee qty 1, unit_price 25,000 ✓ · inv10 buyer null, GSTIN null ✓ · inv04 14/14 items, due null ✓.

**Ablations (sab 10/10, 100%):**

| Setting | Field accuracy | Retries |
|---|---|---|
| guided JSON + layout (default) | 100% | 1 (inv07, early stop) |
| bina retry (`--max-attempts 1`) | 100% | 0 |
| bina guided decoding (`--no-guided`) | 100% | 1 |
| plain text, bina layout (`--text-mode plain`) | 100% | 1 |
| plain + bina guided + bina retry | 100% | 0 |
| Qwen (vision server, 8K context), guided / bina guided, retry / bina | 100% | 0-1 |
| **LLM server down** (`--url` band port) | 47.3% (sirf regex) | 3 × 10, sab `fallback` |

Kya matlab:
1. **Ye 10 documents saaf digital PDFs hain, aur dono models ke liye aasaan.** Retry ka fayda is data pe
   model-error theek karne mein nahi dikha. Retry/feedback ke saare raaste `tests/test_extraction.py` mein fake
   LLM se proven hain (invalid JSON, schema error, misread total, escalation, early stop). Retry ki asli
   value scanned/OCR documents aur chhote models pe dikhegi: agla test wahi.
2. **Business rules ne kaam kiya:** inv07 har setting mein pakda gaya. "Valid JSON" ≠ "sahi data".
3. **Fallback:** server down pe API toot-ti nahi. Har document `fallback` + 4 core fields (40/40) ke saath
   aata hai. Regex bhi inhi documents pe tune kiya (pehle 62%: layout spacing, "Dated", buyer GSTIN pehle).

### Step 5: API + monitoring

- `POST /extract` (multipart PDF, `doc_type=invoice`) aur `POST /documents/{id}/extract` (pehle upload kiya
  document; dusre workspace ka → 404). Hamesha 200 + `status`: extraction ka "fail" bhi ek valid jawab hai.
- Metrics: `rag_extractions_total{doc_type,status}`, `rag_extraction_attempts`, `rag_extraction_duration_seconds`.
  Grafana mein 2 naye panels; alert `RagExtractionFallbacks` (15 min mein koi fallback/failed = LLM server dekho).

### Interview talking points (Task 4)

- **"LLM se reliable JSON kaise?"** Teen layers: (1) guided decoding (`response_format: json_schema`):
  syntax pakka; (2) Pydantic: types/formats, `extra="forbid"`; (3) business rules: meaning (arithmetic).
  Fail pe exact errors ke saath retry, aakhri attempt pe zyada reasoning, phir deterministic fallback.
- **"Validation fail aur document galat, farak kaise?"** Feedback ke baad model wahi value de = wo document
  se sahi padh raha hai → `needs_review`, retry band. Printed value kabhi "theek" nahi karte.
- **"Accuracy kaise naapi?"** Field-level, rules pehle se tay, null-vs-value hallucination galat gina, aur
  manual review. 100% pe ruka nahi: set aasaan hai, fix same set pe hua, isliye v1 bhi report kiya.
- **"Tax India Q2"**: same pipeline, alag schema (GST return rows): schema + rules + registry entry.

## Task 5: LangGraph agent + MCP

**Done when:** ek multi-part sawaal pe poora graph chalta hai, approval pause ke saath. ✅
Asli LLM (gpt-oss:120b) ke saath: 3-part sawaal → 3 sub-questions → 3 parallel searches (MCP ke through) →
combined report → **pause** → revise (feedback) → phir pause → approve → final report. ~6 s, 4.4K tokens.

### Step 1: Graph (`app/agent/graph.py`)

```
START → plan ──Send × N (parallel)──> retrieve ──> draft ──> ⏸ approval ──approve──> finalize → END
                                                     ^           │
                                                     └─ revise ──┤
                                                    stop ← reject / guardrail
```

| Node | Kya karta hai | Fail ho to |
|---|---|---|
| `plan` | LLM sawaal ko ≤4 self-contained sub-questions mein todta hai (guided JSON + Pydantic `Plan`) | poora sawaal hi ek sub-question (note ke saath) |
| `retrieve` | har sub-question ka search, `Send` fan-out = ek superstep mein **parallel** | sirf wahi finding mein error, baaki chalte hain |
| `draft` | saare sources global `[n]` numbering (dedupe) → ek report, har sub-question ka `## ` section | extractive draft (top passages + citations) |
| `approval` | **insaan**: approve / revise (+feedback) / reject | - |
| `finalize` | jo approve hua **wahi** final + sirf cite hue sources ki list. Koi naya LLM call nahi | - |

State `TypedDict` hai; parallel nodes `findings` mein `operator.add` reducer se jodte hain. `tokens_used`,
`steps`, `notes`, `reviews` bhi reducers (har node apna hissa jodta hai). Workspace state mein server set karta
hai (auth se), user kabhi nahi.

**Draft format check (Task 4 jaisa):** live run mein gpt-oss ne kabhi sections chhod diye aur apna citation
format `【5†L1-L3】` diya. Ab: native format → `[n]` normalize; check: citations hain, koi `[n]` jo exist nahi
karta (gadha hua) nahi, har sub-question ka section; fail → errors ke saath **1 retry** (budget ho to).
3 parallel live runs mein se 1 ko retry chahiye tha, retry ne theek kiya.

### Step 2: Human approval pause + checkpointer

- Graph `interrupt_before=["approval"]` pe rukta hai. State **SQLite checkpointer** (`AsyncSqliteSaver`,
  `data/agent_checkpoints.db`, Docker mein `/data` volume) mein har superstep ke baad save. Run id = `thread_id`.
- Decision: `aupdate_state({"decision": ...})` phir `ainvoke(None)` → graph wahin se aage. Revise →
  draft node feedback + pichla draft leke naya draft → **phir pause**.
- **Kyun dynamic `interrupt()` nahi?** Python 3.10 (hamara venv + Docker image) pe async nodes ke andar
  `interrupt()` "outside of a runnable context" deta hai (contextvars 3.11 se pehle async tasks mein propagate
  nahi hote). Prototype mein pakda. Static breakpoint + `update_state` documented pattern hai aur 3.10 pe chalta hai.
- **Restart test (live):** run pause pe, API process restart, `GET` → `awaiting_approval`, approve → final. ✅
- SQLite `agent_runs` table: ownership (doosre workspace ka run = 404) aur woh status jo graph state mein
  nahi likh sakte (`timed_out` / `failed`: graph beech mein cancel hua). Ek run pe ek waqt ek decide (lock);
  dobara decide / timed-out run approve → **409**.

```bash
curl -X POST localhost:8088/agent/runs -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
     -d '{"question": "How does Docker keep data when a container is deleted, and how should background jobs report status?"}'
# -> {"run_id": "...", "status": "awaiting_approval", "draft": "...", "next_actions": ["approve","revise","reject"], "usage": {...}}
curl -X POST localhost:8088/agent/runs/$RUN/decision -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
     -d '{"action": "revise", "feedback": "Only state what the sources support."}'      # -> naya draft, phir pause
curl -X POST localhost:8088/agent/runs/$RUN/decision ... -d '{"action": "approve"}'   # -> status approved + final_report
```

### Step 3: Guardrails

| Guardrail | Kaise | Default (`RAG_AGENT_*`) | Live / test |
|---|---|---|---|
| Max steps | `state.steps` (poore run ke node executions, resume ke baad bhi). Revise loop ka hard stop. LangGraph `recursion_limit` = per-invocation backstop | 20 | test: 2nd revise → `stopped`, `guardrail=max_steps` |
| Max revisions | insaan kitni baar revise; limit pe `next_actions` se `revise` hat jaata hai | 2 | test: `stopped`, `guardrail=max_revisions` |
| Token budget | har reply ka `usage.total_tokens` jodo. Call se pehle: **budget − ab tak − prompt ka andaaza = max_tokens**. < 500 bache → LLM skip, degraded path | 40 000 | live budget 2000: plan chala (276), draft extractive, `guardrail=token_budget` |
| Timeout | har segment `asyncio.wait_for` (insaan ka sochne ka time count nahi). LLM HTTP ka apna timeout | 180 s | live 2 s: planner ke baad `timed_out` |
| Sub-questions / top_k | planner output cap, har search ka top_k | 4 / 4 | test: 6 → 3 capped (note) |

**Bug jo live demo ne pakda:** pehle max_tokens = "bacha budget" tha. Par max_tokens sirf OUTPUT gin'ta hai,
prompt bhi budget khata hai → prompt jitna overshoot. Ab prompt ka andaaza (chars/4) pehle ghataate hain.

Har degradation `notes` mein (insaan ko dikhta hai): "draft: token budget exhausted, extractive draft",
"planner: invalid output, question used as-is", "draft: format check failed, fixed by 1 retry".

### Step 4: Search tool as MCP server (`app/mcp_server.py`)

MCP = tools ka standard plug: server ek baar, koi bhi client (Claude Code, Claude Desktop, IDEs, hamara agent).

- **Design:** MCP server RAG API ke upar patli layer hai (`POST /search`, naya endpoint: wahi hybrid + rerank
  retrieval, bina LLM). Seedha Milvus nahi: auth + workspace isolation ek jagah (API) rehte hain. Server ke paas
  ek workspace ki API key hai; tool argument se workspace badal nahi sakte.
- Tools: `search_documents(query, top_k 1..20)` aur `list_documents()`. Pydantic return types → MCP
  **structured output** (+ JSON schema). `read_only_hint=True`. Galat `top_k` → schema validation error.
- Errors: mcp 2.x anjaan exceptions ka text client se chhupata hai (leak na ho). Jo dikhana hai (401, API down)
  woh `ToolError`.
- Transport: stdio (default, clients subprocess chalate hain) ya `--http` (streamable HTTP).
- (Library note: mcp **2.x** mein `FastMCP` ka naam `MCPServer` hai, `mcp.server.mcpserver`; `Client` ek hi
  class jo stdio / URL / in-process server teeno se judta hai.)

```bash
# MCP client demo: server ko subprocess (stdio) ki tarah chalata hai, tools list + call
RAG_API_KEY=rag_... python scripts/mcp_client_demo.py "where does FastAPI serve docs"

# Agent = MCP client: retrieve node search MCP ke through karta hai; terminal mein approval
RAG_API_KEY=rag_... python scripts/agent_demo.py "Why is Milvus Lite good for prototyping, how many dimensions \
  do BGE-small embeddings have, and where does FastAPI serve its API docs?" --decide "revise:Add a takeaway" approve
#   --token-budget 2000 / --timeout 2  -> guardrails live dekho

# Claude Code mein (aapka MCP client):
claude mcp add rag-search -e RAG_API_URL=http://localhost:8088 -e RAG_API_KEY=rag_... \
  -- $PWD/.venv/bin/python -m app.mcp_server
```

Flow: `agent_demo.py → LangGraph retrieve → MCPSearch → (stdio JSON-RPC) → app.mcp_server → (HTTP) → /search`.
Tests mein yahi poora raasta in-process chalta hai (`mcp.Client(server)` + `httpx.ASGITransport(app)`).

### Step 5: Live results (engineering workspace, 13 PDFs, gpt-oss:120b)

| Run | Result |
|---|---|
| 3-part sawaal, via MCP | 3 sub-questions, 4 sources each, draft 4.1 s / 2.2K tokens → pause; revise ("takeaway line") 1.6 s → pause; approve → final (cited sources only) |
| token budget 2000 | plan 276 tokens, draft extractive, `GUARDRAIL: token_budget` |
| timeout 2 s | `timed_out` after planner |
| 3 parallel runs via `/agent/runs` | sab `awaiting_approval`; 1 ko format retry chahiye tha (fixed) |
| restart beech mein | paused run restart ke baad approve hua |
| double approve | 409 |

**Imaandar findings:**
- Ek draft ki **summary** mein Docker volumes ka daava tha jo kisi source mein nahi (model ki general
  knowledge), jabki usi draft ka Docker section sahi bola "sources mein nahi hai". Format check citations hone ka
  check karta hai, har vaakya ki faithfulness nahi. Isi liye approval node: reviewer ne revise kiya; model ne
  disclaimer joda par daava poora nahi hataya. Agla step: Task 2 ka faithfulness judge draft pe chalana aur
  score approval screen pe dikhana.
- Evaluation chhoti hai (manual runs, ek corpus). Planner quality ka golden set (multi-part sawaal → expected
  sub-questions) abhi nahi hai.

### Step 6: API + monitoring

- `POST /search`, `POST /agent/runs`, `GET /agent/runs`, `GET /agent/runs/{id}`, `POST /agent/runs/{id}/decision`.
  Sab workspace-scoped; run id 32-hex pattern.
- Metrics: `rag_agent_runs_total{status}`, `rag_agent_node_duration_seconds{node}`, `rag_agent_tokens_total{node}`.
  Grafana: 3 naye panels (runs by status, node p95, tokens/min). Alert `RagAgentRunsFailing`
  (15 min mein `timed_out|failed`).
- 19 naye tests (`tests/test_agent.py`): poora graph + pause, revise, reject, ownership/409, har guardrail,
  planner cap/fallback, format retry, failed search, no-LLM, restart (SQLite checkpointer), `/search`, API flow,
  MCP server (tools, structured output, bad key), aur agent → MCP client → MCP server → API → retrieval.

### Interview talking points (Task 5 / Mock 4)

- **"Agent kyun, simple chain kyun nahi?"** Fixed chain ek retrieve karta hai; multi-part sawaal mein har hissa
  alag documents mein hai. Graph: plan → har hisse ka retrieve (parallel) → combine. Graph explicit hai: koi
  "LLM khud tools chune, loop kare" wala open-ended ReAct nahi, isliye har path testable aur bounded hai.
- **"Human-in-the-loop kaise?"** Checkpointer + breakpoint: state disk pe, process restart ke baad bhi resume.
  Jo approve hua wahi final (approve ke baad koi LLM call nahi). Decisions ka audit trail (`reviews`).
- **"Guardrails?"** Steps (loop), token budget (cost; prompt bhi gino, max_tokens output-only hai), timeout
  (latency), revisions. Guardrail lage to crash nahi: degraded path + note, ya explicit `stopped` status.
- **"MCP kya hai, kyun?"** Tools ka standard protocol (JSON-RPC; stdio / HTTP). Ek server, sab clients. Humne
  server ko API ke upar rakha taaki auth/tenancy dobara na likhni pade; server ke paas workspace key hai.
- **"Kya galat ho sakta hai?"** Planner galat tukde kare (eval set nahi); draft ki summary unsupported claim
  kare (dekha); in-process checkpointer single-process (production: Postgres checkpointer); revise loop cost.

## Task 6: QLoRA fine-tune (invoice → JSON)

**Status:** pipeline ready aur CPU pe smoke-tested; asli training Colab T4 pe (is machine pe GPU nahi hai).
Results neeche bharne hain: `finetune/qlora_invoice_colab.ipynb` chalao → `task6_results.zip`.

### Setup

| Item | Value |
|---|---|
| Task | Task 4 wala: invoice PDF text (layout mode) → fixed JSON (`Invoice` schema) |
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` (0.5B option notebook mein) |
| Method | QLoRA: base 4-bit NF4 (frozen) + LoRA rank 16, alpha 32, dropout 0.05, all linear layers |
| Training data | 400 synthetic invoices (`finetune/make_dataset.py`): 4 layout families, INR/USD/EUR/GBP, Indian/Western/European number formats, 6 date formats, GST/IGST/VAT/sales tax, discounts, advance + balance due, buyer GSTIN printed (role trap), receipts |
| Training | 3 epochs, lr 2e-4 cosine, effective batch 16, max 2048 tokens; loss **sirf JSON answer** pe (prompt masked) |
| Prompts | base = Task 4 production prompt (rules + full JSON schema, ~3× lamba); fine-tuned = chhota prompt (sirf key list) |
| Decoding | greedy, single attempt, no retry, no guided JSON: model ki apni kaabiliyat |
| Scoring | Task 4 ka `score_invoice` (field-level, rules pehle se tay) + schema + business rules |

**Test sets (dono training mein nahi):**
- `test_real` (10): Task 4 ke haath se bane invoices. Inke **layouts training mein kabhi nahi aaye**: asli generalisation test.
- `test_synth` (40): training wala generator, alag seed: in-distribution.
- Khaali output bhi null fields pe "sahi" ginta hai: field accuracy ka floor 13.6% (real) / 19.1% (synth).

### Results

| Model | Prompt | test_real fields | test_real docs fully correct | test_synth fields | test_synth docs fully correct | s/doc |
|---|---|---|---|---|---|---|
| gpt-oss:120b (production, reference) | Task 4 + guided JSON | 100% | 10/10 | 100% | 40/40 | ~4.9 (API) |
| Qwen2.5-1.5B base | Task 4 prompt | _pending (Colab)_ | | | | |
| Qwen2.5-1.5B base | short prompt (ablation) | _pending_ | | | | |
| Qwen2.5-1.5B + LoRA | short prompt | _pending_ | | | | |

Training run (dataset size, rank, epochs, training time, GPU, loss): _pending_ (`train_report.json`).

### Data ke bugs jo reference run ne pakde

gpt-oss:120b ko pehle synthetic test pe chalaya (sirf "reference" ke liye), aur usne **generator ke bugs** pakde:
1. 41/174 non-INR training invoices pe currency chhapi hi nahi thi (aur "Head Office: Mumbai" USD invoice pe):
   label USD, document se tay hi nahi ho sakta. Model ne INR kaha = label galat tha, model nahi.
   Fix: non-INR pe currency hamesha chhapo, shehar region ke hisaab se. (test: `test_non_inr_documents_print_their_currency`)
2. US date `02/11/2026`: Feb 11 ya Nov 2, document se tay nahi. Fix: MM/DD sirf jab din > 12.

Iske baad reference 100% / 100%. Seekh: **eval labels ko ek strong model se cross-check karo**: uski
"galtiyan" aksar label ke bugs hoti hain. Ye bugs fine-tuning data mein reh jaate to model ko andaaza lagana sikhate.

### Run

```bash
python finetune/make_dataset.py                      # data/finetune/*.jsonl (committed)
python finetune/reference_gptoss.py                  # production model, same test set (yahin chalta hai)
# Colab (T4): finetune/qlora_invoice_colab.ipynb -> base eval, train, fine-tuned eval, compare, zip
python finetune/compare.py base base-shortprompt finetuned gpt-oss-120b
```

CPU smoke test (code path only, tiny random Qwen2): `train_qlora.py --no-4bit --limit 8 --max-steps 2` aur
`evaluate.py --no-4bit`: transformers **5.x** pe chalaya. Usne pakda ki 5.x mein `warmup_ratio` aur
`evaluation_strategy` hat gaye; script ab installed version ke naam khud chunti hai (Colab ka version pehle se pata nahi).

## Interview talking points (Mock 1 / Mock 3 Q1)

- **"How do you evaluate RAG?"** Retrieval aur generation ko alag-alag measure karo. Retrieval: golden set pe hit@k aur MRR, jo free aur deterministic hain. Generation: LLM-as-judge se faithfulness (claim by claim, context ke against) aur answer relevance. Baseline numbers: hit@5 1.0, MRR 0.923, faithfulness 0.978. Chunk size 1000 se 300 karne pe MRR 0.923 se 1.0 ho gaya. Is tarah har change ka number se faisla hota hai. Judge pe pura bharosa mat karo: spot-check karo aur alag model se judge karwao.

- **"Ingestion request ke andar kyun nahi?"** Latency, timeouts aur retries ki dikkat hai, aur ek lambi PDF poora worker block kar deti hai. Isliye 202 + job id + polling (ya webhook) use kiya.
- **"Is design ki limits kya hain?"** Hardening ke baad job status SQLite mein hai aur restart pe recover hota hai. Par queue abhi bhi in-process hai, isliye sirf ek server process chal sakta hai (Milvus Lite aur SQLite dono single-process hain). Production ke liye: Redis/SQS + Celery/Arq workers, Postgres, S3 file storage, standalone Milvus.
- **"Multi-tenancy kaise?"** Metadata filter + partition key (tenants zyada hon tab). Tenants kam aur bade hon to alag collection ya database per tenant. Filter value hamesha server-side auth se aani chahiye, request body se nahi. Hardening mein yahi kiya: API key se workspace derive hota hai.
- **"Worker crash ho jaaye to?"** DB source of truth hai. Startup pe atke jobs re-queue hote hain, aur ingestion idempotent hai (pehle delete, phir insert), isliye retry safe hai.
- **"Retry pe duplicate upload?"** Content hash (SHA-256) se dedup hota hai, workspace-scoped.
- **"Chunk size kaise choose kiya?"** 1000/150 baseline hai. Ise evaluation set (recall@k) se tune karte hain, andaaze se nahi.
- **"SSE vs WebSocket?"** Token streaming one-way hoti hai, isliye SSE simple hai: plain HTTP, proxies ke saath chalta hai, aur browser `EventSource` se auto-reconnect milta hai.

## Next steps (Task 7+)

Bada/real corpus + golden set (hard set bhi chhota hai: 40 sawaal), "unanswerable" sawaal golden set mein,
alag judge model, re-ranker latency CPU free hone pe dobara naapna / GPU, Milvus server pe tenancy benchmark
aur BM25 stats test dobara, JWT ke liye asli IdP (OIDC/JWKS, RS256), roles (viewer vs editor),
external queue (Redis + Arq/Celery) aur multi-process workers, Docker Compose with standalone Milvus + Postgres,
rate limiting per API key, key rotation/listing endpoints.
Task 4 se: scanned/photo invoices (OCR ya vision model, jo GPU server pe hai) jahan retry ki asli value
dikhegi, held-out invoice set (asli vendors ke), resume/report schemas, extraction ko ingestion job mein jodna
(upload pe auto-extract, result SQLite mein).
Task 5 se: draft pe faithfulness judge (Task 2 wala) aur score approval screen pe, planner ka golden set
(multi-part sawaal → expected sub-questions), Postgres checkpointer (multi-process), approval UI / webhook
notification, MCP server pe OAuth (abhi API key env mein), revise pe sirf naye sub-questions ka re-retrieve.
