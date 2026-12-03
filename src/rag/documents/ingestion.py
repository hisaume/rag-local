from collections.abc import Iterator
from os import scandir
from pathlib import Path

import psycopg

from rag.config import Settings
from rag.documents.chunking import chunk_document
from rag.documents.loaders import extract_document, read_source
from rag.domain import (
    EmbeddingProfile,
    FileIngestError,
    ImportEntry,
    ImportReport,
    IngestResult,
    RagError,
    UnsupportedSource,
)
from rag.operations.profiles import check_digest, model_for
from rag.storage import repository


def ingest_file(path: Path, settings: Settings) -> IngestResult:
    source = read_source(path)
    with repository.collection(settings.database_url, write=True) as connection:
        active = repository.profile(connection)
        existing = repository.document_version(connection, str(source.path))
        model = model_for(settings, active, ingest=True)
        if existing is not None and existing.sha256 == source.sha256:
            return IngestResult(existing.document_id, "skipped")
    document = extract_document(source)
    chunks = chunk_document(document, settings.chunking)
    digest = check_digest(model, active)
    vectors = model.embed([chunk.content for chunk in chunks], query=False)
    dimensions = len(vectors[0])
    if active is not None and active.embedding.dimensions != dimensions:
        raise RagError("Embedding dimensions changed; use rag reindex.")
    if model.digest() != digest:
        raise RagError(
            "Embedding model changed during ingestion; retry with a stable model."
        )
    desired = repository.Profile(
        EmbeddingProfile(
            settings.embedding_model,
            digest,
            dimensions,
            settings.document_prefix,
            settings.query_prefix,
        ),
        settings.chunking,
    )
    result = repository.store(
        settings.database_url, document, chunks, vectors, desired, expected=existing
    )
    return IngestResult(result.document_id, result.status, document.warnings)


def _folder_entries(directory: Path) -> Iterator[Path | ImportEntry]:
    try:
        with scandir(directory) as stream:
            entries = sorted(stream, key=lambda entry: entry.name)
    except OSError as error:
        yield ImportEntry(
            directory, "failed", reason=f"Cannot enumerate directory: {error}"
        )
        return
    for entry in entries:
        path = Path(entry.path)
        try:
            if entry.is_dir(follow_symlinks=False):
                yield from _folder_entries(path)
            elif not entry.is_dir():
                yield path
        except OSError as error:
            yield ImportEntry(path, "failed", reason=f"Cannot inspect source: {error}")


def ingest_path(path: Path, settings: Settings) -> ImportReport:
    if not path.is_dir():
        result = ingest_file(path, settings)
        return ImportReport(
            (
                ImportEntry(
                    path, result.status, result.document_id, warnings=result.warnings
                ),
            ),
            folder=False,
        )
    entries: list[ImportEntry] = []
    seen: set[Path] = set()
    for entry in _folder_entries(path):
        if isinstance(entry, ImportEntry):
            entries.append(entry)
            continue
        try:
            canonical = entry.resolve(strict=True)
            if canonical in seen:
                continue
            seen.add(canonical)
            result = ingest_file(canonical, settings)
            entries.append(
                ImportEntry(
                    entry, result.status, result.document_id, warnings=result.warnings
                )
            )
        except UnsupportedSource as error:
            entries.append(ImportEntry(entry, "skipped", reason=str(error)))
        except (FileIngestError, OSError, ValueError) as error:
            entries.append(ImportEntry(entry, "failed", reason=str(error)))
        except RagError as error:
            return ImportReport(
                tuple(entries), folder=True, abort_reason=f"{entry}: {error}"
            )
        except psycopg.Error:
            return ImportReport(
                tuple(entries),
                folder=True,
                abort_reason=f"{entry}: PostgreSQL operation failed. Check database availability, schema, and permissions.",
            )
    return ImportReport(tuple(entries), folder=True)
