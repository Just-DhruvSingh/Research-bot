import time
import uuid
from typing import Any, Dict, List

from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from .config import EMBEDDING_DIM, MEMORY_COLLECTION
from .qdrant_store import get_qdrant_client

client = get_qdrant_client()


def init_memory_collection() -> None:
    collections = {c.name for c in client.get_collections().collections}
    if MEMORY_COLLECTION in collections:
        return
    client.create_collection(
        collection_name=MEMORY_COLLECTION,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )


def store_user_memory(user_id: str, embedding: List[float], metadata: Dict[str, Any]) -> str:
    memory_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{user_id}:{time.time_ns()}"))
    payload = {**metadata, "user_id": user_id, "stored_at": int(time.time())}
    client.upsert(
        collection_name=MEMORY_COLLECTION,
        points=[PointStruct(id=memory_id, vector=embedding, payload=payload)],
    )
    return memory_id


def retrieve_user_memory(user_id: str, query_embedding: List[float], limit: int = 3):
    return client.search(
        collection_name=MEMORY_COLLECTION,
        query_vector=query_embedding,
        query_filter=Filter(must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]),
        limit=limit,
        with_payload=True,
    )
