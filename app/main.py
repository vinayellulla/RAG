"""FastAPI application: exposes the RAG pipeline over HTTP.

Run from the project root:
    uvicorn app.main:app --reload

Then open http://127.0.0.1:8000/docs to try it in the browser.
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.rag_chain import answer_question, get_llm
from app.retrieval import get_vector_store
from app.schemas import ErrorResponse, QuestionRequest, QuestionResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("research_assistant")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the slow things (embedding model, Chroma, LLM client) once at startup,
    so the first real request is not slow."""
    logger.info("Starting up: loading vector store and LLM client ...")
    try:
        get_vector_store()
        get_llm()
        logger.info("Startup complete.")
    except Exception:
        # Don't crash: /health will report the problem and requests return clear errors.
        logger.exception("Startup warm-up failed. Check the vector store and GROQ_API_KEY.")
    yield


app = FastAPI(
    title="Research Paper Assistant",
    description="Ask questions about the ingested papers. Answers cite their sources.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Is the service ready? Returns 503 if the vector store can't be opened."""
    try:
        get_vector_store()
    except Exception as error:
        logger.error("Health check failed: %s", error)
        raise HTTPException(
            status_code=503,
            detail="Vector store not available. Run 'python3 -m app.ingestion' first.",
        )
    return {"status": "ok"}


@app.post(
    "/questions",
    response_model=QuestionResponse,
    responses={
        422: {"description": "Invalid request (for example, an empty question)."},
        429: {"model": ErrorResponse, "description": "The LLM service rate limit was hit."},
        503: {"model": ErrorResponse, "description": "Vector store or LLM service unavailable."},
        504: {"model": ErrorResponse, "description": "The LLM service timed out."},
    },
)
def ask(request: QuestionRequest) -> QuestionResponse:
    """Answer a question using only the ingested papers, with citations.

    This is a plain `def` (not `async def`) on purpose: the work is blocking
    (embedding, database and network calls), so FastAPI runs it in a worker
    thread and other requests are not blocked.
    """
    start = time.perf_counter()
    try:
        result = answer_question(request.question, k=request.top_k)
    except FileNotFoundError as error:
        logger.error("Vector store missing: %s", error)
        raise HTTPException(
            status_code=503,
            detail="Vector store not available. Run 'python3 -m app.ingestion' first.",
        )
    except Exception as error:
        name = type(error).__name__
        logger.exception("Question failed (%s)", name)
        if "RateLimit" in name:
            raise HTTPException(
                status_code=429,
                detail="The language model service is rate limited. Try again in a minute.",
                headers={"Retry-After": "60"},
            )
        if "Timeout" in name:
            raise HTTPException(
                status_code=504,
                detail="The language model service timed out. Please try again.",
            )
        if "Connection" in name or "Authentication" in name or "PermissionDenied" in name:
            raise HTTPException(
                status_code=503,
                detail="The language model service is unavailable. Check the API key and network.",
            )
        raise HTTPException(status_code=500, detail="Internal error while answering the question.")

    latency = round(time.perf_counter() - start, 2)
    logger.info(
        "question answered: chars=%d top_k=%d grounded=%s sources=%d latency=%.2fs",
        len(request.question),
        request.top_k,
        result["grounded"],
        len(result["sources"]),
        latency,
    )
    return QuestionResponse(**result, latency_s=latency)

