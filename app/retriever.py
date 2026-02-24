from typing import List

from langchain_community.vectorstores import Qdrant
from qdrant_client.models import Distance, VectorParams

from .config import COLLECTION_NAME, EMBEDDING_DIM, TOP_K
from .qdrant_store import get_embeddings, get_qdrant_client


class RetrieverService:
    def __init__(self) -> None:
        self.client = get_qdrant_client()
        self.vectorstore = None

    def _ensure_vectorstore(self) -> None:
        if self.vectorstore is not None:
            return
        collections = {c.name for c in self.client.get_collections().collections}
        if COLLECTION_NAME not in collections:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            )
        embeddings = get_embeddings()
        self.vectorstore = Qdrant(
            client=self.client,
            collection_name=COLLECTION_NAME,
            embeddings=embeddings,
        )

    def retrieve(self, query: str, k: int = TOP_K) -> List:
        self._ensure_vectorstore()
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})
        return retriever.get_relevant_documents(query)


def get_retriever() -> RetrieverService:
    return RetrieverService()
