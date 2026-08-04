"""FastAPI search endpoint over the PumaChunk collection.

Retrieval only: embeds the query and ranks chunks via Weaviate's near_text.
No answer generation happens here or anywhere else in this project yet.
"""
from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

MAX_LIMIT = 50
DEFAULT_LIMIT = 10

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def shape_result(obj: Any) -> dict:
    """Convert one Weaviate near_text result object into the API's JSON shape."""
    props = obj.properties
    return {
        "chunk_id": props["chunk_id"],
        "text": props["text"],
        "heading": props["heading"],
        "title": props["title"],
        "url": props["url"],
        "content_type": props["content_type"],
        "franchises": props["franchises"],
        "technologies": props["technologies"],
        "sports": props["sports"],
        "distance": obj.metadata.distance,
    }


@app.get("/search")
def search(q: str = "", limit: int = DEFAULT_LIMIT) -> list[dict]:
    q = q.strip()
    if not q:
        raise HTTPException(status_code=400, detail="q is required")
    limit = max(1, min(limit, MAX_LIMIT))

    import weaviate
    from weaviate.classes.query import MetadataQuery

    try:
        with weaviate.connect_to_local(
            host=os.environ.get("WEAVIATE_HOST", "localhost")
        ) as client:
            collection = client.collections.get("PumaChunk")
            response = collection.query.near_text(
                query=q, limit=limit, return_metadata=MetadataQuery(distance=True)
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"Weaviate is unavailable: {exc}"
        )

    return [shape_result(obj) for obj in response.objects]
