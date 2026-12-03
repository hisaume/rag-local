import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import cast

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from rag.documents.loaders import ExtractedDocument
from rag.domain import (
    Chunk,
    ChunkingProfile,
    DocumentPage,
    DocumentPassage,
    DocumentSummary,
    EmbeddingProfile,
    FileIngestError,
    IngestResult,
    RagError,
    SearchResult,
    SourceLocation,
    SourceReference,
)
from rag.storage.database import (
    COLLECTION_LOCK,
    MIGRATION_LOCK,
    require_writes,
    transaction,
)

Connection = psycopg.Connection[tuple[object, ...]]


@dataclass(frozen=True)
class Profile:
    embedding: EmbeddingProfile
    chunking: ChunkingProfile


@contextmanager
def collection(url: str, *, write: bool = False) -> Iterator[Connection]:
    with transaction(url) as connection:
        if write:
            require_writes(connection)
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (COLLECTION_LOCK,))
        if not collection_initialized(connection):
            raise RagError("Database is not initialised; run rag init.")
        yield connection


def collection_initialized(connection: Connection) -> bool:
    tables = connection.execute(
        "SELECT to_regclass('documents'), to_regclass('chunks'), to_regclass('knowledge_base_profile')"
    ).fetchone()
    if tables is None or all(table is None for table in tables):
        return False
    if any(table is None for table in tables):
        raise RagError("Incomplete database schema; restore or migrate the collection.")
    return True


def migration_active(connection: Connection) -> bool:
    return connection.execute(
        "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE locktype = 'advisory' "
        "AND database = (SELECT oid FROM pg_database WHERE datname = current_database()) "
        "AND classid = 0 AND objid = %s AND objsubid = 1 "
        "AND mode = 'ExclusiveLock' AND granted)",
        (MIGRATION_LOCK,),
    ).fetchone() == (True,)


@dataclass(frozen=True)
class CollectionSnapshot:
    documents: int
    chunks: int
    active: Profile | None


def inspect_collection(connection: Connection) -> CollectionSnapshot | None:
    connection.execute("SET LOCAL lock_timeout = '1s'")
    connection.execute("SELECT pg_advisory_xact_lock(%s)", (COLLECTION_LOCK,))
    if not collection_initialized(connection):
        return None
    counts = connection.execute(
        "SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks)"
    ).fetchone()
    assert counts is not None
    documents, chunks = cast(tuple[int, int], counts)
    return CollectionSnapshot(documents, chunks, profile(connection))


def profile(connection: Connection) -> Profile | None:
    row = connection.execute(
        "SELECT embedding_model, embedding_digest, embedding_dimensions, document_prefix, query_prefix, "
        "chunk_size, chunk_overlap, chunker_id FROM knowledge_base_profile WHERE id=1"
    ).fetchone()
    column = connection.execute(
        "SELECT format_type(atttypid, atttypmod), attnotnull FROM pg_attribute "
        "WHERE attrelid='chunks'::regclass AND attname='embedding' AND NOT attisdropped"
    ).fetchone()
    if row is None:
        populated = connection.execute(
            "SELECT EXISTS(SELECT 1 FROM documents) OR EXISTS(SELECT 1 FROM chunks)"
        ).fetchone()
        if column is not None or populated != (False,):
            raise RagError(
                "Inconsistent collection: records or vectors exist without an active profile."
            )
        return None
    values = cast(tuple[str, str | None, int, str, str, int, int, str], row)
    model, digest, dimensions, document_prefix, query_prefix, size, overlap, chunker = (
        values
    )
    if column != (f"vector({dimensions})", True):
        raise RagError(
            "Inconsistent collection: active profile and embedding column disagree."
        )
    return Profile(
        EmbeddingProfile(model, digest, dimensions, document_prefix, query_prefix),
        ChunkingProfile(size, overlap, chunker),
    )


@dataclass(frozen=True)
class DocumentVersion:
    document_id: int
    sha256: str
    updated_at: datetime


def document_version(connection: Connection, path: str) -> DocumentVersion | None:
    row = connection.execute(
        "SELECT id,sha256,updated_at FROM documents WHERE source_path=%s", (path,)
    ).fetchone()
    return (
        None if row is None else DocumentVersion(*cast(tuple[int, str, datetime], row))
    )


def store(
    url: str,
    document: ExtractedDocument,
    chunks: list[Chunk],
    vectors: list[list[float]],
    desired: Profile,
    *,
    expected: DocumentVersion | None = None,
) -> IngestResult:
    with collection(url, write=True) as connection:
        active = profile(connection)
        if active is not None and active != desired:
            raise RagError(
                "Active embedding or chunking profile changed; align settings or use rag reindex for embedding changes."
            )
        current = document_version(connection, str(document.path))
        if current is not None and current.sha256 == document.sha256:
            return IngestResult(current.document_id, "skipped")
        if current != expected:
            raise FileIngestError(
                "Document changed or was deleted during ingestion; retry the import."
            )
        if active is None:
            connection.execute(
                sql.SQL(
                    "ALTER TABLE chunks ADD COLUMN embedding vector({}) NOT NULL"
                ).format(sql.Literal(desired.embedding.dimensions))
            )
            embedding = desired.embedding
            chunking = desired.chunking
            connection.execute(
                "INSERT INTO knowledge_base_profile (embedding_model,embedding_digest,embedding_dimensions,document_prefix,query_prefix,chunk_size,chunk_overlap,chunker_id) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                (
                    embedding.model,
                    embedding.digest,
                    embedding.dimensions,
                    embedding.document_prefix,
                    embedding.query_prefix,
                    chunking.size,
                    chunking.overlap,
                    chunking.chunker_id,
                ),
            )
        if current is None:
            row = connection.execute(
                "INSERT INTO documents (filename,file_type,source_path,sha256,metadata) VALUES (%s,%s,%s,%s,%s) RETURNING id",
                (
                    document.path.name,
                    document.file_type,
                    str(document.path),
                    document.sha256,
                    Jsonb({"extraction": document.extraction}),
                ),
            ).fetchone()
            assert row is not None
            result = IngestResult(cast(int, row[0]), "imported")
        else:
            connection.execute(
                "UPDATE documents SET filename=%s,file_type=%s,sha256=%s,updated_at=clock_timestamp(),metadata=metadata || %s WHERE id=%s",
                (
                    document.path.name,
                    document.file_type,
                    document.sha256,
                    Jsonb({"extraction": document.extraction}),
                    current.document_id,
                ),
            )
            connection.execute(
                "DELETE FROM chunks WHERE document_id=%s", (current.document_id,)
            )
            result = IngestResult(current.document_id, "updated")
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            connection.execute(
                "INSERT INTO chunks (document_id,chunk_index,content,metadata,embedding) VALUES (%s,%s,%s,%s,%s::vector)",
                (
                    result.document_id,
                    index,
                    chunk.content,
                    Jsonb(
                        {
                            "source_location": asdict(chunk.location)
                            if chunk.location is not None
                            else None
                        }
                    ),
                    json.dumps(vector),
                ),
            )
        return result


def search(
    url: str, expected: EmbeddingProfile, vector: list[float], top_k: int
) -> list[SearchResult]:
    with collection(url) as connection:
        active = profile(connection)
        if active is None or active.embedding != expected:
            raise RagError(
                "Active embedding profile changed during search; retry with matching settings."
            )
        rows = connection.execute(
            "SELECT d.id,d.filename,c.chunk_index,c.content, "
            "c.metadata, "
            "c.embedding <=> %s::vector AS distance FROM chunks c JOIN documents d ON d.id=c.document_id "
            "ORDER BY distance, d.id, c.chunk_index LIMIT %s",
            (json.dumps(vector), top_k),
        ).fetchall()
        results = []
        for row in rows:
            document_id, filename, index, content, metadata, distance = cast(
                tuple[int, str, int, str, object, float], row
            )
            location = _decode_location(metadata)
            results.append(
                SearchResult(
                    content,
                    SourceReference(document_id, filename, index, location),
                    distance,
                )
            )
        return results


def _decode_location(metadata: object) -> SourceLocation | None:
    try:
        if not isinstance(metadata, dict):
            raise ValueError
        if "source_location" in metadata:
            location = metadata["source_location"]
            if location is None:
                return None
            if not isinstance(location, dict):
                raise ValueError
            return SourceLocation(location["unit"], location["start"], location["end"])
        if "line_start" in metadata or "line_end" in metadata:
            return SourceLocation("line", metadata["line_start"], metadata["line_end"])
        return None
    except KeyError, ValueError:
        raise RagError(
            "Invalid stored chunk source location. Restore its metadata or re-import the source after deleting its stored document."
        ) from None


def has_documents(connection: Connection) -> bool:
    return connection.execute("SELECT EXISTS(SELECT 1 FROM documents)").fetchone() == (
        True,
    )


def get_document(
    url: str, document_id: int, start_chunk: int, limit: int
) -> DocumentPage:
    with collection(url) as connection:
        summary = connection.execute(
            "SELECT filename, updated_at, (SELECT count(*) FROM chunks WHERE document_id=%s) "
            "FROM documents WHERE id=%s",
            (document_id, document_id),
        ).fetchone()
        if summary is None:
            raise RagError(f"Unknown document ID: {document_id}.")
        filename, updated_at, chunk_count = cast(tuple[str, datetime, int], summary)
        if start_chunk > chunk_count:
            raise RagError(
                f"start_chunk is past the end of document {document_id} ({chunk_count} chunks)."
            )
        rows = connection.execute(
            "SELECT chunk_index, content, metadata FROM chunks WHERE document_id=%s "
            "AND chunk_index >= %s ORDER BY chunk_index LIMIT %s",
            (document_id, start_chunk, limit),
        ).fetchall()
        passages = [
            DocumentPassage(
                content,
                SourceReference(
                    document_id, filename, index, _decode_location(metadata)
                ),
            )
            for index, content, metadata in cast(list[tuple[int, str, object]], rows)
        ]
        end = start_chunk + len(passages)
        return DocumentPage(
            document_id,
            filename,
            chunk_count,
            updated_at,
            passages,
            end if end < chunk_count else None,
        )


def list_documents(url: str) -> list[DocumentSummary]:
    with collection(url) as connection:
        rows = connection.execute(
            "SELECT d.id,d.filename,d.source_path,count(c.id),d.updated_at "
            "FROM documents d LEFT JOIN chunks c ON c.document_id=d.id "
            "GROUP BY d.id ORDER BY d.id"
        ).fetchall()
        return [
            DocumentSummary(*cast(tuple[int, str, str, int, datetime], row))
            for row in rows
        ]


def delete_document(url: str, document_id: int) -> None:
    if not 0 < document_id <= 9223372036854775807:
        raise RagError("Document ID must be an integer from 1 to 9223372036854775807.")
    with collection(url, write=True) as connection:
        row = connection.execute(
            "DELETE FROM documents WHERE id=%s RETURNING id", (document_id,)
        ).fetchone()
        if row is None:
            raise RagError(f"Unknown document ID: {document_id}.")
