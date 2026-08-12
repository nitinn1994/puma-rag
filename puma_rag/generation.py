"""OpenAI answer generation. The only module that imports `openai`.

The SDK is imported lazily inside open_stream so this module - and its tests -
import cleanly without the package installed, matching the lazy-weaviate
pattern in cli.py and retrieval.py.
"""
from __future__ import annotations

import os
from typing import Any, Iterator

DEFAULT_MODEL = "gpt-4o-mini"
TEMPERATURE = 0.2
MAX_TOKENS = 600


class GenerationUnavailable(RuntimeError):
    """Generation cannot be attempted at all - e.g. no API key configured."""


class GenerationError(RuntimeError):
    """The provider rejected or failed the request."""


def require_key() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise GenerationUnavailable("OPENAI_API_KEY is not set")


def open_stream(messages: list[dict]) -> Any:
    """Start a streaming completion.

    This performs the HTTP request, so authentication, rate-limit and
    connection failures raise here - before any bytes have been streamed to
    the client. That ordering is what lets the API answer with a clean 502
    instead of an error buried inside a 200 stream.
    """
    require_key()
    import openai

    try:
        client = openai.OpenAI()
        return client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", DEFAULT_MODEL),
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=True,
        )
    except Exception as exc:
        raise GenerationError(str(exc)) from exc


def iter_deltas(stream: Any) -> Iterator[str]:
    for event in stream:
        choices = getattr(event, "choices", None) or []
        if not choices:
            continue
        text = getattr(choices[0].delta, "content", None)
        if text:
            yield text
