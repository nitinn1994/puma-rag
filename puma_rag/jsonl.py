"""JSONL persistence. Keeps scraping and loading independent stages."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from pydantic import BaseModel

from puma_rag.schema import Chunk, EnrichedArticle


def write_jsonl(path: str | Path, models: Sequence[BaseModel]) -> None:
    """Write one JSON object per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for model in models:
            handle.write(model.model_dump_json() + "\n")


def _read(path: str | Path, model: type[BaseModel]) -> list:
    with Path(path).open(encoding="utf-8") as handle:
        return [
            model.model_validate(json.loads(line))
            for line in handle
            if line.strip()
        ]


def read_articles(path: str | Path) -> list[EnrichedArticle]:
    return _read(path, EnrichedArticle)


def read_chunks(path: str | Path) -> list[Chunk]:
    return _read(path, Chunk)
