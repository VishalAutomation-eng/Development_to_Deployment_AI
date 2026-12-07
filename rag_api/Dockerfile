# ---------- RAG API: production image ----------
# Python version wahi jo local .venv mein hai (3.10), taaki "mere laptop pe chalta tha" wali problem na ho.
FROM python:3.10-slim

# Python ko container-friendly banao:
#  - .pyc files mat likho, output turant logs mein bhejo (buffer mat karo)
#  - pip cache mat rakho (image chhoti rahe)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed

WORKDIR /app

# 1) Pehle sirf requirements copy + install.
#    Docker har step ko cache karta hai: code badlega to bhi ye (slow) step dobara nahi chalega,
#    jab tak requirements.txt na badle.
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2) Embedding model build ke time hi download kar lo.
#    Warna container start hote hi internet se ~130 MB model khinchega (slow + fail ho sakta hai).
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"
# Task 3: cross-encoder re-ranker model (~80 MB) bhi image mein
RUN python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"

# 3) Ab app ka code copy karo (.dockerignore .env/.venv/data ko bahar rakhta hai).
COPY . .

# 4) Root user se app chalana risky hai: ek normal user banao.
#    /data = persistent data (Milvus Lite, SQLite, uploads). EC2 par yahan disk/volume mount hoga.
RUN useradd --create-home --uid 1000 appuser \
 && mkdir -p /data/uploads \
 && chown -R appuser:appuser /data /opt/fastembed
USER appuser

# App ke settings ko batao ki data /data mein rakhe (code ke andar /app/data mein nahi)
ENV RAG_UPLOAD_DIR=/data/uploads \
    RAG_MILVUS_URI=/data/milvus_rag.db \
    RAG_SQLITE_PATH=/data/rag_meta.db \
    RAG_AGENT_CHECKPOINT_PATH=/data/agent_checkpoints.db

VOLUME ["/data"]
EXPOSE 8010

# Docker khud check karega ki app zinda hai ya nahi
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=4)" || exit 1

# 0.0.0.0 zaroori hai: 127.0.0.1 par sunega to container ke bahar se koi connect nahi kar paayega
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8010"]
