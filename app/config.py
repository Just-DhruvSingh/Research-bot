import os
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"

if load_dotenv:
    load_dotenv(dotenv_path=ENV_PATH)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333").strip()
QDRANT_TIMEOUT_SECONDS = _env_float("QDRANT_TIMEOUT_SECONDS", 10.0)
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "research_documents").strip()
MEMORY_COLLECTION = os.getenv("MEMORY_COLLECTION", "research_memory").strip()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
EMBEDDING_DIM = _env_int("EMBEDDING_DIM", 384)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "huggingface").strip().lower()
HF_MODEL_ID = os.getenv("HF_MODEL_ID", "mistralai/Mistral-7B-Instruct-v0.2").strip()
HF_API_KEY = os.getenv("HF_API_KEY", "").strip()
HF_API_BASE_URL = os.getenv("HF_API_BASE_URL", "https://router.huggingface.co/v1/chat/completions").strip()
HF_TIMEOUT_SECONDS = _env_float("HF_TIMEOUT_SECONDS", 25.0)
HF_MAX_NEW_TOKENS = _env_int("HF_MAX_NEW_TOKENS", 700)
HF_TEMPERATURE = _env_float("HF_TEMPERATURE", 0.2)
HF_RETRY_TOTAL = _env_int("HF_RETRY_TOTAL", 3)
HF_RETRY_BACKOFF_SECONDS = _env_float("HF_RETRY_BACKOFF_SECONDS", 0.5)

DOCS_PATH = os.getenv("DOCS_PATH", "data/docs").strip()
BATCH_SIZE = _env_int("BATCH_SIZE", 64)
CHUNK_SIZE = _env_int("CHUNK_SIZE", 800)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 100)
TOP_K = _env_int("TOP_K", 5)
MAX_CONTEXT_CHARS = _env_int("MAX_CONTEXT_CHARS", 12000)

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper().strip()


def get_docs_path() -> Path:
    return Path(DOCS_PATH).expanduser().resolve()


def validate_required_settings() -> Optional[str]:
    if LLM_PROVIDER == "huggingface" and not HF_API_KEY:
        return "HF_API_KEY is missing. Set it in environment or .env file."
    if LLM_PROVIDER not in {"huggingface", "openai"}:
        return "LLM_PROVIDER must be 'huggingface' or 'openai'."
    return None
