import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import cast

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from rag.documents.loaders import TextDocument
from rag.domain import (
    Chunk,
    ChunkingProfile,
    DocumentSummary,
    EmbeddingProfile,
    IngestResult,
    RagError,
    SearchResult,
)
from rag.storage.database import transaction

Connection = psycopg.Connection[tuple[object, ...]]


@dataclass(frozen=True)
class Profile:
    embedding: EmbeddingProfile
    chunking: ChunkingProfile


@contextmanager
def collection(url: str) -> Iterator[Connection]:
    with transaction(url) as connection:
        connection.execute("SELECT pg_advisory_xact_lock(728143901)")
        tables = connection.execute(
            "SELECT to_regclass('documents'), to_regclass('chunks'), to_regclass('knowledge_base_profile')"
        ).fetchone()
        if tables is None or any(table is None for table in tables):
            raise RagError("Database is not initialised; run rag init.")
        yield connection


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
    document: TextDocument,
    chunks: list[Chunk],
    vectors: list[list[float]],
    desired: Profile,
    *,
    expected: DocumentVersion | None = None,
) -> IngestResult:
    with collection(url) as connection:
        active = profile(connection)
        if active is not None and active != desired:
            raise RagError(
                "Active embedding or chunking profile changed; align settings or use rag reindex for embedding changes."
            )
        current = document_version(connection, str(document.path))
        if current is not None and current.sha256 == document.sha256:
            return IngestResult(current.document_id, "skipped")
        if current != expected:
            raise RagError(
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
                "INSERT INTO documents (filename,file_type,source_path,sha256) VALUES (%s,'txt',%s,%s) RETURNING id",
                (document.path.name, str(document.path), document.sha256),
            ).fetchone()
            assert row is not None
            result = IngestResult(cast(int, row[0]), "imported")
        else:
            connection.execute(
                "UPDATE documents SET filename=%s,file_type='txt',sha256=%s,updated_at=clock_timestamp() WHERE id=%s",
                (document.path.name, document.sha256, current.document_id),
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
                    Jsonb({"line_start": chunk.line_start, "line_end": chunk.line_end}),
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
            "(c.metadata->>'line_start')::int,(c.metadata->>'line_end')::int, "
            "c.embedding <=> %s::vector AS distance FROM chunks c JOIN documents d ON d.id=c.document_id "
            "ORDER BY distance, d.id, c.chunk_index LIMIT %s",
            (json.dumps(vector), top_k),
        ).fetchall()
        return [
            SearchResult(*cast(tuple[int, str, int, str, int, int, float], row))
            for row in rows
        ]


def has_documents(connection: Connection) -> bool:
    return connection.execute("SELECT EXISTS(SELECT 1 FROM documents)").fetchone() == (
        True,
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
    with collection(url) as connection:
        row = connection.execute(
            "DELETE FROM documents WHERE id=%s RETURNING id", (document_id,)
        ).fetchone()
        if row is None:
            raise RagError(f"Unknown document ID: {document_id}.")
