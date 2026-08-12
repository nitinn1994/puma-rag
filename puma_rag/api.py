"""FastAPI search endpoint over the PumaChunk collection.

Retrieval only: embeds the query and ranks chunks via Weaviate's near_text or
hybrid search. No answer generation happens here or anywhere else in this
project yet.
"""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from puma_rag import retrieval
from puma_rag.schema import CONTENT_TYPES

SEARCH_MAX_LIMIT = 50
SEARCH_DEFAULT_LIMIT = 10

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET"],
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
