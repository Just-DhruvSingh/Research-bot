from typing import List, Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=3, max_length=4000)


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    latency: float
    tokens_used: int
    confidence: Literal["Low", "Medium", "High"]
    request_id: str
    provider: str
    model: str
