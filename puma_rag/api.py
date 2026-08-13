"""FastAPI endpoints over the PumaChunk collection.

`GET /search` and `GET /search/compare` embed the query and rank chunks via
Weaviate's near_text or hybrid search (see `puma_rag/retrieval.py`).
`POST /answer` runs the same retrieval, then streams a grounded answer
generated over the retrieved chunks (see `puma_rag/generation.py` and
`puma_rag/prompting.py`) as Server-Sent Events.
"""
from __future__ import annotations

import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from puma_rag import generation, prompting, retrieval
from puma_rag.schema import CONTENT_TYPES

SEARCH_MAX_LIMIT = 50
SEARCH_DEFAULT_LIMIT = 10

ANSWER_MAX_LIMIT = 20
ANSWER_DEFAULT_LIMIT = 8

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _validate(q: str, mode: str, alpha: float | None, content_type: str | None) -> str:
    q = q.strip()
    if not q:
        raise HTTPException(status_code=400, detail="q is required")
    if mode not in retrieval.STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=f"mode must be one of: {', '.join(retrieval.STRATEGIES)}",
        )
    if alpha is not None:
        if mode == retrieval.SEMANTIC:
            raise HTTPException(status_code=400, detail="alpha applies to mode=hybrid only")
        if not 0.0 <= alpha <= 1.0:
            raise HTTPException(status_code=400, detail="alpha must be between 0.0 and 1.0")
    if content_type is not None and content_type not in CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"content_type must be one of: {', '.join(CONTENT_TYPES)}",
        )
    return q


def _connect():
    """Open a Weaviate client, mapping any failure to 503.

    Callers use this as a context manager and must finish retrieving before
    returning a streaming response - see POST /answer.
    """
    import weaviate

    try:
        return weaviate.connect_to_local(host=os.environ.get("WEAVIATE_HOST", "localhost"))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Weaviate is unavailable: {exc}")


def _retrieve(q, mode, alpha, content_type, limit) -> list[dict]:
    try:
        with _connect() as client:
            if mode == retrieval.SEMANTIC:
                return retrieval.semantic_search(client, q, limit, content_type)
            return retrieval.hybrid_search(
                client, q, limit, alpha if alpha is not None else retrieval.DEFAULT_ALPHA,
                content_type,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Weaviate is unavailable: {exc}")


class AnswerRequest(BaseModel):
    q: str = ""
    limit: int = ANSWER_DEFAULT_LIMIT
    mode: str = retrieval.HYBRID
    alpha: float | None = None
    content_type: str | None = None


@app.get("/search")
def search(
    q: str = "",
    limit: int = SEARCH_DEFAULT_LIMIT,
    mode: str = retrieval.SEMANTIC,
    alpha: float | None = None,
    content_type: str | None = None,
) -> list[dict]:
    q = _validate(q, mode, alpha, content_type)
    limit = max(1, min(limit, SEARCH_MAX_LIMIT))
    return _retrieve(q, mode, alpha, content_type, limit)


@app.get("/search/compare")
def search_compare(
    q: str = "",
    limit: int = SEARCH_DEFAULT_LIMIT,
    alpha: float = retrieval.DEFAULT_ALPHA,
    content_type: str | None = None,
) -> dict:
    q = _validate(q, retrieval.HYBRID, alpha, content_type)
    limit = max(1, min(limit, SEARCH_MAX_LIMIT))

    try:
        with _connect() as client:
            semantic = retrieval.semantic_search(client, q, limit, content_type)
            hybrid = retrieval.hybrid_search(client, q, limit, alpha, content_type)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Weaviate is unavailable: {exc}")

    return {
        "query": q,
        "limit": limit,
        "alpha": alpha,
        "semantic": semantic,
        "hybrid": hybrid,
        "comparison": retrieval.compare_results(semantic, hybrid),
    }


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _context_event(mode: str, chunks: list[dict]) -> str:
    return _sse(
        "context",
        {"mode": mode, "chunks": [{"n": n, **c} for n, c in enumerate(chunks, start=1)]},
    )


@app.post("/answer")
def answer(request: AnswerRequest):
    q = _validate(request.q, request.mode, request.alpha, request.content_type)
    limit = max(1, min(request.limit, ANSWER_MAX_LIMIT))

    # Checked before retrieval: a missing key must fail loudly and cheaply, not
    # after a round trip to Weaviate.
    try:
        generation.require_key()
    except generation.GenerationUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Generation is unavailable: {exc}")

    # Retrieval finishes - and the Weaviate connection closes - before the
    # stream opens, so a retrieval failure is still an honest HTTP status.
    chunks = _retrieve(q, request.mode, request.alpha, request.content_type, limit)

    if not chunks:
        return StreamingResponse(
            _refusal_stream(request.mode),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    try:
        stream = generation.open_stream(prompting.build_messages(q, chunks))
    except generation.GenerationError as exc:
        raise HTTPException(status_code=502, detail=f"Generation failed: {exc}")

    return StreamingResponse(
        _answer_stream(request.mode, chunks, stream),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


def _refusal_stream(mode: str):
    """No chunks retrieved: a fixed reply, no model call, no tokens spent."""
    yield _context_event(mode, [])
    yield _sse("token", {"text": prompting.REFUSAL})
    yield _sse("citations", {"citations": []})
    yield _sse("done", {})


def _answer_stream(mode: str, chunks: list[dict], stream):
    yield _context_event(mode, chunks)
    parts: list[str] = []
    try:
        try:
            for delta in generation.iter_deltas(stream):
                parts.append(delta)
                yield _sse("token", {"text": delta})
        except Exception as exc:
            # The 200 and its headers are long gone, so a mid-stream failure
            # can only be reported inside the stream. Citations are skipped:
            # the answer is truncated and its markers may be incomplete.
            yield _sse("error", {"detail": f"Generation failed mid-stream: {exc}"})
        else:
            yield _sse(
                "citations",
                {"citations": prompting.select_citations("".join(parts), chunks)},
            )
    finally:
        # Runs on normal completion, on a mid-loop exception, and on
        # GeneratorExit (the client disconnecting closes this generator).
        # Not every stream object - real SDK objects across versions, and
        # test stubs - implements close(), so this is best-effort cleanup,
        # not a required interface.
        close = getattr(stream, "close", None)
        if close is not None:
            close()
    yield _sse("done", {})
