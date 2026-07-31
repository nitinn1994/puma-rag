"""Pydantic models forming the contract between pipeline stages."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CONTENT_TYPES = ("care_guide", "buying_guide", "product_tech", "styling", "heritage")
SOURCES = ("eu_puma", "catchup")

ContentType = Literal["care_guide", "buying_guide", "product_tech", "styling", "heritage"]
Source = Literal["eu_puma", "catchup"]


class RawDoc(BaseModel):
    """An unparsed payload exactly as fetched. Committed as a test fixture."""
    model_config = ConfigDict(extra="forbid")

    url: str
    source: Source
    slug: str
    payload: str
    fetched_at: datetime


class Section(BaseModel):
    """One headed section of an article, before chunking."""
    model_config = ConfigDict(extra="forbid")

    heading: str
    level: int
    text: str


class ParsedArticle(BaseModel):
    """Source-agnostic article. Both adapters converge here."""
    model_config = ConfigDict(extra="forbid")

    article_id: str
    url: str
    slug: str
    source: Source
    locale: str
    title: str
    title_clean: str
    excerpt: str
    site_categories: list[str] = Field(default_factory=list)
    author: str | None = None
    published_at: datetime | None = None
    modified_at: datetime | None = None
    read_time_min: int | None = None
    hero_image: str | None = None
    product_links: list[str] = Field(default_factory=list)
    related_urls: list[str] = Field(default_factory=list)
    view_count: int | None = None
    is_featured: bool = False
    body_text: str
    sections: list[Section] = Field(default_factory=list)


class EnrichedArticle(ParsedArticle):
    """ParsedArticle plus the derived PUMA taxonomy."""

    content_type: ContentType
    series: str | None = None
    franchises: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    sports: list[str] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    word_count: int
    section_count: int
    content_hash: str
    scraped_at: datetime


class Chunk(BaseModel):
    """The retrieval unit. Filter fields are denormalised from the article."""
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    article_id: str
    text: str
    heading: str
    heading_path: str
    chunk_index: int

    source: Source
    content_type: ContentType
    series: str | None = None
    franchises: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    sports: list[str] = Field(default_factory=list)
    published_at: datetime | None = None
    url: str
    title: str
