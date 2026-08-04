"""Turn article sections into retrieval chunks.

Sections come pre-split at H2/H3 by `sectioning`. This module only handles
size normalisation: merging sections too small to stand alone and splitting
ones too large to embed well.
"""
from __future__ import annotations

from puma_rag.schema import Chunk, EnrichedArticle, Section

MIN_CHUNK_WORDS = 40
MAX_CHUNK_WORDS = 400


def merge_short_sections(sections: list[Section]) -> list[Section]:
    """Fold sections under MIN_CHUNK_WORDS into the following section.

    A heading with little or no text of its own (`Frequently asked
    questions`) is a signpost, not an answer. The successor's heading wins,
    since that is what the merged text is actually about. A short *final*
    section is kept as-is - there is nothing to merge it into.
    """
    out: list[Section] = []
    carried: list[str] = []

    for index, section in enumerate(sections):
        text = " ".join(carried + [section.text]).strip()
        is_last = index == len(sections) - 1

        if len(text.split()) < MIN_CHUNK_WORDS and not is_last:
            carried = [f"{section.heading} {text}".strip()]
            continue

        out.append(
            Section(heading=section.heading, level=section.level, text=text)
        )
        carried = []

    if carried and out:
        tail = out[-1]
        out[-1] = Section(
            heading=tail.heading,
            level=tail.level,
            text=f"{tail.text} {' '.join(carried)}".strip(),
        )
    return out


def _split_long(text: str) -> list[str]:
    """Break text over MAX_CHUNK_WORDS into word-bounded pieces."""
    words = text.split()
    if len(words) <= MAX_CHUNK_WORDS:
        return [text]
    return [
        " ".join(words[i : i + MAX_CHUNK_WORDS])
        for i in range(0, len(words), MAX_CHUNK_WORDS)
    ]


def build_chunks(article: EnrichedArticle) -> list[Chunk]:
    """Produce the retrieval units for one article."""
    chunks: list[Chunk] = []
    index = 0

    for section in merge_short_sections(article.sections):
        # `sectioning` always heads the intro (first) section with the
        # article's own title (Task 4 design). Prefixing that heading with
        # the title again would duplicate it verbatim, adding no context to
        # the embedding while inflating the chunk's word count for nothing.
        heading_path = (
            article.title
            if section.heading == article.title
            else f"{article.title} > {section.heading}"
        )
        for piece in _split_long(section.text):
            chunks.append(
                Chunk(
                    chunk_id=f"{article.article_id}#{index}",
                    article_id=article.article_id,
                    text=f"{heading_path}\n\n{piece}",
                    heading=section.heading,
                    heading_path=heading_path,
                    chunk_index=index,
                    source=article.source,
                    content_type=article.content_type,
                    series=article.series,
                    franchises=article.franchises,
                    technologies=article.technologies,
                    sports=article.sports,
                    published_at=article.published_at,
                    url=article.url,
                    title=article.title,
                )
            )
            index += 1

    return chunks
