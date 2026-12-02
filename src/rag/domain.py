from dataclasses import dataclass
from datetime import datetime
from typing import Literal


class RagError(Exception):
    """An actionable document, model, or collection error."""


@dataclass(frozen=True)
class Chunk:
    content: str
    line_start: int
    line_end: int


@dataclass(frozen=True)
class EmbeddingProfile:
    model: str
    digest: str | None
    dimensions: int
    document_prefix: str
    query_prefix: str


@dataclass(frozen=True)
class ChunkingProfile:
    size: int
    overlap: int
    chunker_id: str


@dataclass(frozen=True)
class SearchResult:
    document_id: int
    filename: str
    chunk_index: int
    content: str
    line_start: int
    line_end: int
    distance: float


@dataclass(frozen=True)
class IngestResult:
    document_id: int
    status: Literal["imported", "updated", "skipped"]


@dataclass(frozen=True)
class DocumentSummary:
    document_id: int
    filename: str
    source_path: str
    chunk_count: int
    updated_at: datetime
