"""Split a content root into headed sections.

Shared by both adapters so the two sources cannot drift apart.
"""
from __future__ import annotations

import re

from bs4 import Comment, NavigableString, Tag

from puma_rag.schema import Section

_HEADINGS = ("h2", "h3")
# Tags whose text must never be treated as article content.
_SKIP_ANCESTOR_TAGS = ("script", "style", "noscript")

_WHITESPACE_RE = re.compile(r"\s+")


def _collapse(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _ancestors_within(node: NavigableString, root: Tag):
    """Yield `node`'s ancestor tags up to (not including) `root`.

    `node.parents` walks all the way to the document root, past `root`
    itself. Without this bound, a `root` that happens to be nested inside
    an `h2`/`h3`/`script` (e.g. an adapter passes the wrong node) would
    match one of those ancestors past `root` and silently skip every string
    in the whole subtree -- total data loss with no error raised.
    """
    for parent in node.parents:
        if parent is root:
            return
        yield parent


def extract_sections(root: Tag, title: str) -> list[Section]:
    """Return sections in document order.

    Walks text nodes rather than a fixed list of block tags. catchup's
    article body sits in nested `<div>` wrappers (`div.gradientnone` >
    `div.row.articleText` > `div.col`), not `<p>` tags, so a walk restricted
    to `h2`/`h3`/`p`/`li` finds the headings but almost none of the body.
    Adding "div" to that tag list doesn't work either: those wrappers are
    nested, and `Tag.get_text()` on each ancestor returns the same text, so
    every paragraph would be counted once per ancestor div. Walking
    `root.descendants` and picking out `NavigableString`s visits each string
    exactly once regardless of how deep its wrapper nesting goes.

    Text before the first heading becomes an intro section headed by `title`
    at level 1. Consecutive identical headings collapse to one, because
    catchup renders each h2 twice.
    """
    sections: list[Section] = []
    heading, level = title, 1
    parts: list[str] = []
    last_heading: tuple[str, str] | None = None

    def flush() -> None:
        if heading == title and level == 1 and not parts:
            return  # no intro text; don't emit an empty intro
        sections.append(
            Section(heading=heading, level=level, text=" ".join(parts).strip())
        )

    for node in root.descendants:
        if isinstance(node, Tag):
            if node.name not in _HEADINGS:
                continue  # body text is picked up via its NavigableStrings below
            text = node.get_text(" ", strip=True)
            if not text:
                continue
            if (node.name, text) == last_heading:
                continue  # duplicate heading from .headlineBlock
            last_heading = (node.name, text)
            flush()
            heading, level, parts = text, int(node.name[1]), []
            continue

        # Comment subclasses NavigableString, and catchup's payload opens
        # with "<!-- post header -->". Without this check that comment text
        # would be walked as if it were article content.
        if isinstance(node, Comment):
            continue

        if not isinstance(node, NavigableString):
            continue

        ancestors = list(_ancestors_within(node, root))

        # A heading's own text nodes are descendants of the section they
        # open; without this exclusion the heading text would be duplicated
        # into the body of the very section it titles.
        if any(isinstance(p, Tag) and p.name in _HEADINGS for p in ancestors):
            continue

        # Never treat script/style/noscript contents as article text.
        if any(
            isinstance(p, Tag) and p.name in _SKIP_ANCESTOR_TAGS for p in ancestors
        ):
            continue

        text = _collapse(str(node))
        if text:
            parts.append(text)

    flush()
    return sections
