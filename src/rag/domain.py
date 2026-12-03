from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal


class RagError(Exception):
    """An actionable document, model, or collection error."""


class FileIngestError(RagError):
    """An ingestion failure confined to one source file."""


class UnsupportedSource(FileIngestError):
    """A source with no supported file extension."""


@dataclass(frozen=True)
class SourceLocation:
    unit: Literal["line", "page", "paragraph"]
    start: int
    end: int

    def __post_init__(self) -> None:
        if (
            self.unit not in ("line", "page", "paragraph")
            or type(self.start) is not int
            or type(self.end) is not int
            or not 1 <= self.start <= self.end
        ):
            raise ValueError("Invalid source location")


@dataclass(frozen=True)
class SourceReference:
    document_id: int
    filename: str
    chunk_index: int
    location: SourceLocation | None


@dataclass(frozen=True)
class Chunk:
    content: str
    location: SourceLocation | None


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
    content: str
    reference: SourceReference
    distance: float


@dataclass(frozen=True)
class DocumentPassage:
    content: str
    reference: SourceReference


@dataclass(frozen=True)
class DocumentPage:
    document_id: int
    filename: str
    chunk_count: int
    updated_at: datetime
    chunks: list[DocumentPassage]
    next_chunk_index: int | None


@dataclass(frozen=True)
class Answered:
    text: str
    references: tuple[SourceReference, ...]


@dataclass(frozen=True)
class InsufficientEvidence:
    pass


@dataclass(frozen=True)
class IngestResult:
    document_id: int
    status: Literal["imported", "updated", "skipped"]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class DocumentSummary:
    document_id: int
    filename: str
    source_path: str
    chunk_count: int
    updated_at: datetime


@dataclass(frozen=True)
class ImportEntry:
    path: Path
    status: Literal["imported", "updated", "skipped", "failed"]
    document_id: int | None = None
    reason: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ImportReport:
    entries: tuple[ImportEntry, ...]
    folder: bool
    abort_reason: str | None = None
