"""Task 4: structured extraction (invoice -> Pydantic) with retry + fallback."""
from functools import lru_cache

from .extractor import ExtractionResult, Extractor  # noqa: F401


@lru_cache
def get_extractor() -> Extractor:
    """App ka extractor. LLM = .env ka self-hosted server; na ho to sirf regex fallback."""
    from app.config import get_settings
    from app.llm import resolve_provider

    from .client import OpenAICompatibleLLM
    s = get_settings()
    llm = None
    if s.ollama_url and resolve_provider() == "ollama":
        llm = OpenAICompatibleLLM(s.ollama_url, s.ollama_model, guided=s.extraction_guided)
    return Extractor(llm, max_attempts=s.extraction_max_attempts, guided=s.extraction_guided)
