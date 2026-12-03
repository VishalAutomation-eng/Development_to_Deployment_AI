"""Pydantic request/response models — API ka 'contract'.

FastAPI inhi se validation karta hai (galat input -> 422) aur /docs (OpenAPI) generate karta hai.
"""
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

# workspace_id sirf safe characters — yeh Milvus filter expression mein jaata hai,
# isliye strict pattern injection se bachata hai.
WORKSPACE_PATTERN = r"^[A-Za-z0-9_\-]{1,64}$"


class JobStatus(str, Enum):
    queued = "queued"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class UploadResponse(BaseModel):
    job_id: str
    document_id: str
    workspace_id: str
    filename: str
    status: JobStatus
    status_url: str
    duplicate: bool = False   # same content pehle se indexed -> naya job nahi bana


class JobInfo(BaseModel):
    job_id: str
    document_id: str
    workspace_id: str
    filename: str
    status: JobStatus
    stage: str = "queued"                 # parsing / chunking / embedding / indexing
    num_pages: int | None = None
    num_chunks: int | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentInfo(JobInfo):
    """Document = job + content hash. /documents endpoints yahi lautate hain."""
    sha256: str


class CreateKeyRequest(BaseModel):
    workspace_id: str = Field(..., pattern=WORKSPACE_PATTERN, examples=["acme"])
    name: str = Field(default="default", max_length=100)


class CreateKeyResponse(BaseModel):
    workspace_id: str
    api_key: str = Field(description="Sirf ek baar dikhega — save kar lo")


class WhoAmI(BaseModel):
    workspace_id: str


class ChatRequest(BaseModel):
    # Task 2: workspace_id yahan NAHI — API key se aata hai (auth.current_workspace)
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    """Ek retrieved chunk — SSE 'sources' event mein client ko bheja jaata hai."""
    document_id: str
    filename: str
    page: int
    chunk_index: int
    score: float
    text: str


class HealthResponse(BaseModel):
    status: str
    llm_mode: str
    embedding_provider: str
