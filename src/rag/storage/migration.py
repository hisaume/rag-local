import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import cast

import psycopg
from psycopg import sql

from rag.domain import EmbeddingProfile, RagError
from rag.storage.database import COLLECTION_LOCK, MIGRATION_LOCK, transaction
from rag.storage.repository import Connection, collection_initialized


@contextmanager
def migration_session(url: str) -> Iterator[Connection]:
    with transaction(url) as connection:
        if connection.execute(
            "SELECT pg_try_advisory_lock(%s)", (MIGRATION_LOCK,)
        ).fetchone() != (True,):
            raise RagError(
                "A write or reindex is in progress. Try again when it finishes."
            )
        if not collection_initialized(connection):
            raise RagError("Database is not initialised; run rag init.")
        connection.commit()
        yield connection


def chunk_batches(connection: Connection) -> Iterator[list[tuple[int, str]]]:
    last_id = 0
    while True:
        with connection.transaction():
            rows = connection.execute(
                "SELECT id, content FROM chunks WHERE id > %s ORDER BY id LIMIT 32",
                (last_id,),
            ).fetchall()
        if not rows:
            return
        batch = cast(list[tuple[int, str]], rows)
        last_id = batch[-1][0]
        yield batch


def create_staging(connection: Connection, dimensions: int) -> None:
    with connection.transaction():
        connection.execute(
            sql.SQL(
                "CREATE TEMP TABLE rag_reindex_vectors (chunk_id bigint PRIMARY KEY, embedding vector({}) NOT NULL)"
            ).format(sql.Literal(dimensions))
        )


def stage_batch(
    connection: Connection, chunk_ids: Sequence[int], vectors: list[list[float]]
) -> None:
    with connection.transaction(), connection.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO pg_temp.rag_reindex_vectors (chunk_id, embedding) VALUES (%s, %s::vector)",
            [
                (chunk_id, json.dumps(vector))
                for chunk_id, vector in zip(chunk_ids, vectors, strict=True)
            ],
        )


def promote(connection: Connection, target: EmbeddingProfile, staged: int) -> None:
    try:
        with connection.transaction():
            connection.execute("SET LOCAL lock_timeout = '5s'")
            connection.execute("SELECT pg_advisory_xact_lock(%s)", (COLLECTION_LOCK,))
            connection.execute(
                sql.SQL(
                    "ALTER TABLE chunks ADD COLUMN next_embedding vector({})"
                ).format(sql.Literal(target.dimensions))
            )
            copied = connection.execute(
                "UPDATE chunks SET next_embedding = staged.embedding "
                "FROM pg_temp.rag_reindex_vectors AS staged WHERE chunks.id = staged.chunk_id"
            ).rowcount
            if copied != staged:
                raise RagError("Staged embeddings do not match the stored chunks.")
            connection.execute(
                "ALTER TABLE chunks ALTER COLUMN next_embedding SET NOT NULL, DROP COLUMN embedding"
            )
            connection.execute(
                "ALTER TABLE chunks RENAME COLUMN next_embedding TO embedding"
            )
            updated = connection.execute(
                "UPDATE knowledge_base_profile SET embedding_model=%s, embedding_digest=%s, "
                "embedding_dimensions=%s, document_prefix=%s, query_prefix=%s, activated_at=clock_timestamp() WHERE id=1",
                (
                    target.model,
                    target.digest,
                    target.dimensions,
                    target.document_prefix,
                    target.query_prefix,
                ),
            ).rowcount
            if updated != 1:
                raise RagError("Active profile disappeared during reindex.")
    except psycopg.errors.LockNotAvailable:
        raise RagError(
            "Could not lock the collection for promotion; retry reindex."
        ) from None
    except psycopg.OperationalError:
        raise RagError(
            "Could not confirm reindex promotion; run rag status before retrying."
        ) from None
