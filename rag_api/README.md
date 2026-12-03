# RAG API (Task 1 + Task 2)

FastAPI + Milvus Lite + fastembed + Claude. PDF upload karo, background mein index hota hai,
aur `/chat` pe SSE se streaming answer milta hai. Har workspace ka data alag rehta hai.

- **Task 1:** baseline pipeline (upload, ingestion, streaming chat, workspace filter)
- **Task 2:** evaluation harness: 50 sawaalon ka golden set, hit@5 + MRR, faithfulness + answer relevance
  (LLM-as-judge), aur `python eval.py`. [Neeche Task 2 section](#task-2-evaluation-harness) dekho.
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
pytest -q                                    # 18 tests, offline (servers call nahi karte)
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
│   ├── vectorstore.py       Milvus Lite: insert + workspace-filtered search
│   ├── jobs.py              IngestionQueue (async worker pool, restart recovery)
│   ├── db.py                [Extra] SQLite: workspaces, api_keys, documents/jobs
│   ├── auth.py              [Extra] Bearer API key -> workspace_id
│   ├── llm.py               Claude streaming (+ offline fallback)
│   └── main.py              FastAPI routes, SSE
├── evaluation/              [Task 2] metrics.py (hit@k, MRR), judge.py (faithfulness, relevance)
├── eval.py                  [Task 2] ek command: index -> retrieve -> answer -> judge -> table
├── scripts/                 sample PDFs, bulk upload, SSE chat client, create_api_key
├── tests/                   end-to-end + chunker tests
└── data/                    uploads/, milvus_rag.db, rag_meta.db (git ignored)
    └── eval/golden_set.jsonl  [Task 2] 50 Q&A + source (results/ git ignored)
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

## Interview talking points (Mock 1 / Mock 3 Q1)

- **"How do you evaluate RAG?"** Retrieval aur generation ko alag-alag measure karo. Retrieval: golden set pe hit@k aur MRR, jo free aur deterministic hain. Generation: LLM-as-judge se faithfulness (claim by claim, context ke against) aur answer relevance. Baseline numbers: hit@5 1.0, MRR 0.923, faithfulness 0.978. Chunk size 1000 se 300 karne pe MRR 0.923 se 1.0 ho gaya. Is tarah har change ka number se faisla hota hai. Judge pe pura bharosa mat karo: spot-check karo aur alag model se judge karwao.

- **"Ingestion request ke andar kyun nahi?"** Latency, timeouts aur retries ki dikkat hai, aur ek lambi PDF poora worker block kar deti hai. Isliye 202 + job id + polling (ya webhook) use kiya.
- **"Is design ki limits kya hain?"** Hardening ke baad job status SQLite mein hai aur restart pe recover hota hai. Par queue abhi bhi in-process hai, isliye sirf ek server process chal sakta hai (Milvus Lite aur SQLite dono single-process hain). Production ke liye: Redis/SQS + Celery/Arq workers, Postgres, S3 file storage, standalone Milvus.
- **"Multi-tenancy kaise?"** Metadata filter + partition key (tenants zyada hon tab). Tenants kam aur bade hon to alag collection ya database per tenant. Filter value hamesha server-side auth se aani chahiye, request body se nahi. Hardening mein yahi kiya: API key se workspace derive hota hai.
- **"Worker crash ho jaaye to?"** DB source of truth hai. Startup pe atke jobs re-queue hote hain, aur ingestion idempotent hai (pehle delete, phir insert), isliye retry safe hai.
- **"Retry pe duplicate upload?"** Content hash (SHA-256) se dedup hota hai, workspace-scoped.
- **"Chunk size kaise choose kiya?"** 1000/150 baseline hai. Ise evaluation set (recall@k) se tune karte hain, andaaze se nahi.
- **"SSE vs WebSocket?"** Token streaming one-way hoti hai, isliye SSE simple hai: plain HTTP, proxies ke saath chalta hai, aur browser `EventSource` se auto-reconnect milta hai.

## Next steps (Task 3+)

Bada/real corpus + golden set (abhi retrieval saturate hai), "unanswerable" sawaal golden set mein,
alag judge model, hybrid search (BM25 + vector), reranker,
external queue (Redis + Arq/Celery) aur multi-process workers, Docker Compose with standalone Milvus + Postgres,
rate limiting per API key, key rotation/listing endpoints.
