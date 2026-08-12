"""Live end-to-end answer tests against a running `api` service.

Marked `live`; excluded from the default run by pyproject's `addopts`.

Unlike `test_api.py` (in-process FastAPI `TestClient`, which buffers a
`StreamingResponse` body instead of delivering it over a socket), these
tests need an actual HTTP server so the SSE stream is genuinely chunked -
that is the only way a real network round-trip could expose a streaming
bug. So this hits a real `api` process directly with `requests`, and parses
Server-Sent Events by hand the same way `web/src/answerStream.js` does: the
backend writes each event as `event: <name>\\ndata: <json>\\n\\n`
(`puma_rag/api.py`'s `_sse`), so blocks are separated by a blank line and
each block carries exactly one event/data pair.

Requires:
- `docker compose up -d api` (or an equivalent process) serving
  `http://localhost:8000` (override with `PUMA_RAG_API_BASE`), backed by a
  loaded Weaviate corpus.
- A real `OPENAI_API_KEY` set in the `api` process's environment.

Run explicitly:
    python3 -m pytest tests/test_live_answer.py -m live -v
"""
from __future__ import annotations

import json
import os

import pytest
import requests

from puma_rag import prompting

pytestmark = pytest.mark.live

BASE_URL = os.environ.get("PUMA_RAG_API_BASE", "http://localhost:8000")
TIMEOUT_SECONDS = 60


def _parse_block(block: str) -> tuple[str, dict] | None:
    event = None
    data = ""
    for line in block.split("\n"):
        if line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data += line[len("data:"):].strip()
    if not event or not data:
        return None
    try:
        return event, json.loads(data)
    except json.JSONDecodeError:
        return None


def _post_answer(payload: dict) -> dict:
    """POST /answer against a real server and collect all SSE events.

    Mirrors `answerStream.js`'s buffering: blocks are separated by a blank
    line, and the trailing fragment is flushed once the connection closes.
    """
    events: list[tuple[str, dict]] = []
    buffer = ""
    with requests.post(
        f"{BASE_URL}/answer", json=payload, stream=True, timeout=TIMEOUT_SECONDS,
    ) as response:
        response.raise_for_status()
        for text_chunk in response.iter_content(chunk_size=None, decode_unicode=True):
            if not text_chunk:
                continue
            buffer += text_chunk
            while "\n\n" in buffer:
                block, buffer = buffer.split("\n\n", 1)
                parsed = _parse_block(block)
                if parsed:
                    events.append(parsed)
    if buffer.strip():
        parsed = _parse_block(buffer)
        if parsed:
            events.append(parsed)

    context = next(
        (data for name, data in events if name == "context"),
        {"mode": None, "chunks": []},
    )
    citations = next(
        (data["citations"] for name, data in events if name == "citations"),
        [],
    )
    return {
        "events": events,
        "context": context,
        "text": "".join(data["text"] for name, data in events if name == "token"),
        "citations": citations,
        "errors": [data for name, data in events if name == "error"],
        "done": any(name == "done" for name, _ in events),
    }



# Substrings that indicate an actual refusal, not merely "sounds similar to
# REFUSAL". A generic-vocabulary-overlap similarity score (e.g.
# difflib.SequenceMatcher ratio) was tried and rejected: a confidently wrong,
# non-refusing answer about PUMA products shares enough vocabulary and
# sentence shape with REFUSAL to score above a workable threshold purely by
# coincidence, which would let this test pass on a hallucination. Substring
# matching against phrases that only appear in an actual refusal is
# falsifiable in the way a fuzzy score is not: a hallucinated answer making
# concrete claims about shoes has no reason to contain any of these.
_REFUSAL_PHRASES = (
    "couldn't find",
    "could not find",
    "cannot find",
    "can't find",
    "don't have information",
    "do not have information",
    "don't have that information",
    "do not have that information",
    "no information about",
    "not covered in",
    "unable to find",
    "not able to find",
    "not in puma's articles",
    "not in the articles",
    "no answer to that",
    "couldn't locate",
    "could not locate",
)


def _looks_like_refusal(text: str) -> bool:
    """Exact match against `prompting.REFUSAL`, or a refusal-specific phrase.

    The model isn't required to repeat REFUSAL verbatim - system prompt rule
    3 only asks it to "say plainly" it could not find an answer - but that
    rule's own wording ("say plainly that you could not find it in PUMA's
    articles") makes a literal echo of "could not find" / "couldn't find"
    likely. `_REFUSAL_PHRASES` covers that plus a handful of plausible
    paraphrases the model might use instead, all of which are specific to
    refusing rather than generic vocabulary that any PUMA-topic answer might
    share with REFUSAL.
    """
    normalized = text.strip().lower()
    if normalized == prompting.REFUSAL.strip().lower():
        return True
    return any(phrase in normalized for phrase in _REFUSAL_PHRASES)


# UNVERIFIED PENDING A REAL `-m live` RUN: nobody has executed these against
# a loaded corpus, a running `api` service, and a real OPENAI_API_KEY yet.


def test_care_question_answers_with_grounded_citations():
    """R5's grounding guarantee, positive case: a well-covered care question
    gets a real answer, and every citation traces back to a retrieved chunk."""
    result = _post_answer({"q": "how do I stop my trainers smelling?"})

    assert not result["errors"], f"unexpected error event(s): {result['errors']}"
    assert result["done"], "stream never emitted a done event"
    assert result["text"].strip(), "expected a non-empty streamed answer"
    assert result["citations"], "expected at least one citation for a well-covered care question"

    chunk_ids = {c["chunk_id"] for c in result["context"]["chunks"]}
    for citation in result["citations"]:
        assert citation["chunk_id"] in chunk_ids, (
            f"citation {citation!r} references a chunk_id not present in the "
            "retrieved context event - R5's grounding guarantee is violated"
        )


def test_off_corpus_question_refuses_and_cites_nothing():
    """R5's grounding guarantee, negative case: the KING / Martin Luther King
    style test - an off-topic question must never be answered from outside
    knowledge, on the real model, not just the no-chunks-retrieved fast path."""
    result = _post_answer({"q": "who won the 1998 World Cup?"})

    assert not result["errors"], f"unexpected error event(s): {result['errors']}"
    assert result["citations"] == [], "off-corpus question must cite nothing (R5)"
    assert _looks_like_refusal(result["text"]), (
        f"expected a refusal resembling prompting.REFUSAL, got: {result['text']!r}"
    )
