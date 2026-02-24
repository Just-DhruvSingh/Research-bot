import threading
import hashlib
from functools import lru_cache
from typing import List

from qdrant_client import QdrantClient

from .config import EMBEDDING_DIM, EMBEDDING_MODEL, PROJECT_ROOT, QDRANT_TIMEOUT_SECONDS, QDRANT_URL

_embeddings_lock = threading.Lock()


class FallbackEmbeddings:
    """Deterministic local fallback when transformer backends are unavailable."""

    def __init__(self, size: int) -> None:
        self.size = size

    def _embed(self, text: str) -> List[float]:
        digest = hashlib.sha256((text or "").encode("utf-8")).digest()
        values = []
        while len(values) < self.size:
            for b in digest:
                values.append((b / 127.5) - 1.0)
                if len(values) >= self.size:
                    break
        return values

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

    def __call__(self, text: str) -> List[float]:
        return self.embed_query(text)


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    try:
        client = QdrantClient(url=QDRANT_URL, timeout=QDRANT_TIMEOUT_SECONDS)
        client.get_collections()
        return client
    except Exception:
        local_path = str(PROJECT_ROOT / ".qdrant_local")
        return QdrantClient(path=local_path)


@lru_cache(maxsize=1)
def get_embeddings():
    # singleton load for local embedding model
    with _embeddings_lock:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            return HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception:
            try:
                from langchain_community.embeddings import HuggingFaceEmbeddings
                return HuggingFaceEmbeddings(
                    model_name=EMBEDDING_MODEL,
                    encode_kwargs={"normalize_embeddings": True},
                )
            except Exception:
                return FallbackEmbeddings(size=EMBEDDING_DIM)
