import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from .config import MAX_CONTEXT_CHARS, validate_required_settings
from .exceptions import AppError
from .llm import generate_answer
from .llm_provider import LLMProviderError
from .models import QueryRequest, QueryResponse
from .retriever import get_retriever
from .utils import configure_logging, get_request_logger, new_request_id, truncate_text

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    error_message = validate_required_settings()
    if error_message:
        logger.error(error_message, extra={"request_id": "startup"})
        app.state.retriever = None
        app.state.ready = False
        yield
        return

    try:
        app.state.retriever = await run_in_threadpool(get_retriever)
        app.state.ready = True
    except Exception:
        logger.exception("failed to initialize retriever", extra={"request_id": "startup"})
        app.state.retriever = None
        app.state.ready = False

    yield


app = FastAPI(title="Research Agent API", version="2.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or new_request_id()
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["x-request-id"] = request_id
    return response


@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError):
    request_id = getattr(request.state, "request_id", "-")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.error_code, "message": exc.message, "request_id": request_id},
    )


@app.exception_handler(LLMProviderError)
async def llm_error_handler(request: Request, exc: LLMProviderError):
    request_id = getattr(request.state, "request_id", "-")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.error_code, "message": exc.message, "request_id": request_id},
    )


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException):
    request_id = getattr(request.state, "request_id", "-")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "http_error", "message": str(exc.detail), "request_id": request_id},
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "-")
    logger.exception("unhandled_error", extra={"request_id": request_id})
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "message": "Unexpected server error", "request_id": request_id},
    )


@app.get("/healthz")
def healthz() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@app.get("/readyz")
def readyz(request: Request) -> JSONResponse:
    if not getattr(request.app.state, "ready", False):
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    return JSONResponse({"status": "ready"})


@app.post("/query", response_model=QueryResponse)
async def query_agent(payload: QueryRequest, request: Request):
    request_id = getattr(request.state, "request_id", "-")
    req_logger = get_request_logger(__name__, request_id)

    retriever = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise AppError("Retriever is not initialized", status_code=503, error_code="retriever_unavailable")

    start_time = time.perf_counter()

    try:
        docs = await run_in_threadpool(retriever.retrieve, payload.query)
    except Exception as exc:
        raise AppError("Document retrieval failed", status_code=500, error_code="retrieval_failed") from exc
    if not docs:
        raise AppError("No relevant documents found", status_code=404, error_code="no_documents")

    context = "\n\n".join([doc.page_content for doc in docs])
    context = truncate_text(context, MAX_CONTEXT_CHARS)

    try:
        llm_response = await run_in_threadpool(generate_answer, context, payload.query)
    except LLMProviderError:
        raise
    except Exception as exc:
        raise AppError("Answer generation failed", status_code=500, error_code="generation_failed") from exc

    latency = round(time.perf_counter() - start_time, 3)
    confidence = "High" if len(docs) >= 4 else "Medium" if len(docs) >= 2 else "Low"

    sources = [
        doc.metadata.get("source")
        or doc.metadata.get("source_path")
        or doc.metadata.get("file_name")
        or "unknown"
        for doc in docs
    ]

    req_logger.info(
        "query_complete user_id=%s latency=%.3f docs=%d tokens=%d provider=%s model=%s",
        payload.user_id,
        latency,
        len(docs),
        llm_response.total_tokens,
        llm_response.provider,
        llm_response.model,
    )

    return QueryResponse(
        answer=llm_response.text,
        sources=sources,
        latency=latency,
        tokens_used=llm_response.total_tokens,
        confidence=confidence,
        request_id=request_id,
        provider=llm_response.provider,
        model=llm_response.model,
    )
