"""The prompt surface: context formatting, the system prompt, citation parsing.

All pure. No OpenAI import, no client, no I/O - so the entire prompt contract
is unit-tested offline, the way weaviate_loader.py's property builders are.
"""
from __future__ import annotations

import re

SYSTEM_PROMPT = """You are PUMA's product and care assistant. You answer \
customer questions about PUMA footwear and apparel - how to care for it, which \
gear to choose, and how PUMA's technologies work - using only the numbered \
PUMA article extracts provided with each question.

Rules:
1. Use only the numbered extracts. Never use outside knowledge about PUMA or \
any other brand.
2. Support each factual claim with the number of the extract it came from, in \
square brackets, e.g. [2].
3. If the extracts do not answer the question, say plainly that you could not \
find it in PUMA's articles and cite nothing. Do not guess and do not answer \
from general knowledge.
4. Never invent product names, prices, sizes, availability, or release dates.
5. Do not mention "extracts", "context", "chunks", or "documents" - write as an \
assistant that simply knows the material.
6. Be concise: at most 180 words, plain prose or short bullets."""

REFUSAL = (
    "I couldn't find anything in PUMA's articles that answers that. Try "
    "rephrasing, or ask about product care, choosing gear, or PUMA's "
    "technologies."
)

_MARKER = re.compile(r"\[(\d{1,2})\]")


def format_context(chunks: list[dict]) -> str:
    """Numbered blocks. The numbering is what citation markers refer to.

    Scores are deliberately absent: the prompt must be identical for a given
    chunk set whichever strategy retrieved it, so that any difference between
    two answers is attributable to retrieval alone.
    """
    return "\n\n".join(
        f"[{n}] {c['title']} - {c['heading']}\n{c['url']}\n{c['text']}"
        for n, c in enumerate(chunks, start=1)
    )


def build_messages(q: str, chunks: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"PUMA article extracts:\n\n{format_context(chunks)}\n\n"
                f"Customer question: {q}"
            ),
        },
    ]


def cited_indices(text: str, count: int) -> list[int]:
    """Markers in order of appearance, deduped, out-of-range discarded.

    A model citing [9] against 8 extracts loses the marker rather than
    producing a citation that points at nothing.
    """
    seen: list[int] = []
    for match in _MARKER.findall(text):
        n = int(match)
        if 1 <= n <= count and n not in seen:
            seen.append(n)
    return seen


def select_citations(text: str, chunks: list[dict]) -> list[dict]:
    return [
        {
            "n": n,
            "chunk_id": chunks[n - 1]["chunk_id"],
            "title": chunks[n - 1]["title"],
            "heading": chunks[n - 1]["heading"],
            "url": chunks[n - 1]["url"],
        }
        for n in cited_indices(text, len(chunks))
    ]
