import hashlib
import logging
import time
import uuid
from pathlib import Path
from typing import Iterable, List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pypdf import PdfReader
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from .config import (
    BATCH_SIZE,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_DIM,
    get_docs_path,
)
from .qdrant_store import get_embeddings, get_qdrant_client

logger = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in {".pdf", ".txt"}:
            yield path


def _load_documents(file_path: Path) -> List[Document]:
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        return [Document(page_content=text, metadata={"source_path": str(file_path), "file_name": file_path.name})]
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        docs: List[Document] = []
        for page_idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source_path": str(file_path), "file_name": file_path.name, "page": page_idx + 1},
                )
            )
        return docs
    return []


def _ensure_collection() -> None:
    client = get_qdrant_client()
    collections = {c.name for c in client.get_collections().collections}
    if COLLECTION_NAME in collections:
        return
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )


def _is_checksum_indexed(checksum: str) -> bool:
    client = get_qdrant_client()
    result = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=Filter(must=[FieldCondition(key="checksum", match=MatchValue(value=checksum))]),
        exact=True,
    )
    return result.count > 0


def ingest_documents(docs_path: str | None = None) -> None:
    root = Path(docs_path).expanduser().resolve() if docs_path else get_docs_path()
    if not root.exists() or not root.is_dir():
        logger.warning("docs directory missing: %s", root)
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    try:
        embeddings = get_embeddings()
    except Exception:
        logger.exception("unable to initialize embedding model")
        return
    client = get_qdrant_client()

    try:
        _ensure_collection()
    except Exception:
        logger.exception("unable to initialize qdrant collection")
        return

    total_files = 0
    ingested_files = 0
    ingested_chunks = 0

    for file_path in _iter_files(root):
        total_files += 1
        checksum = _sha256(file_path)

        try:
            docs = _load_documents(file_path)
            chunks = splitter.split_documents(docs)
        except Exception:
            logger.exception("failed preprocessing file=%s", file_path)
            continue

        if not chunks:
            continue

        ingested_files += 1
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            texts = [d.page_content for d in batch if (d.page_content or "").strip()]
            if not texts:
                continue

            try:
                vectors = embeddings.embed_documents(texts)
            except Exception:
                logger.exception("embedding failure file=%s batch=%d", file_path.name, i)
                break

            points: List[PointStruct] = []
            valid_docs = [d for d in batch if (d.page_content or "").strip()]
            for j, (doc, vector) in enumerate(zip(valid_docs, vectors, strict=False)):
                chunk_index = i + j
                source_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{checksum}:{chunk_index}"))
                metadata = {
                    "checksum": checksum,
                    "source_path": str(file_path),
                    "file_name": file_path.name,
                    "chunk_index": chunk_index,
                    "ingested_at": int(time.time()),
                    **(doc.metadata or {}),
                }
                payload = {
                    "page_content": doc.page_content,
                    "metadata": metadata,
                }
                points.append(PointStruct(id=source_id, vector=vector, payload=payload))

            if not points:
                continue

            try:
                client.upsert(collection_name=COLLECTION_NAME, points=points)
                ingested_chunks += len(points)
            except Exception:
                logger.exception("qdrant upsert failure file=%s batch=%d", file_path.name, i)
                break

    logger.info(
        "ingestion_complete total_files=%d ingested_files=%d ingested_chunks=%d",
        total_files,
        ingested_files,
        ingested_chunks,
    )


if __name__ == "__main__":
    ingest_documents()
