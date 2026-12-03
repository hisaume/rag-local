from collections.abc import Iterator
from contextlib import contextmanager

import psycopg

from rag.domain import RagError
from rag.storage.schema import INITIAL_SCHEMA_SQL

COLLECTION_LOCK = 728143901
MIGRATION_LOCK = 728143902


class SchemaError(Exception):
    """The database contains an incomplete or unexpected application schema."""


@contextmanager
def transaction(url: str) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    with psycopg.connect(
        url, connect_timeout=5, options="-c search_path=public"
    ) as connection:
        yield connection


def require_writes(connection: psycopg.Connection[tuple[object, ...]]) -> None:
    if connection.execute(
        "SELECT pg_try_advisory_xact_lock_shared(%s)", (MIGRATION_LOCK,)
    ).fetchone() != (True,):
        raise RagError("Reindex in progress. Try again when it finishes.")


def initialise(url: str) -> None:
    with transaction(url) as connection:
        require_writes(connection)
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (COLLECTION_LOCK,))
        tables = connection.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name IN "
            "('documents', 'chunks', 'knowledge_base_profile')"
        ).fetchall()
        if not tables:
            connection.execute(INITIAL_SCHEMA_SQL)
        elif len(tables) == 3:
            _validate_schema(connection)
        else:
            raise SchemaError(
                "Incomplete database schema; restore or migrate it before initialisation."
            )


def _validate_schema(connection: psycopg.Connection[tuple[object, ...]]) -> None:
    extension = connection.execute(
        "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    if extension is None:
        raise SchemaError("The vector extension is missing.")

    active = connection.execute(
        "SELECT embedding_dimensions FROM knowledge_base_profile WHERE id=1"
    ).fetchone()

    # Compare with the contractual schema in a transaction-local reference schema.
    # Always roll back this savepoint so no reference objects are committed.
    connection.execute("SAVEPOINT schema_reference")
    try:
        connection.execute("CREATE SCHEMA rag_schema_reference")
        connection.execute("SET LOCAL search_path TO rag_schema_reference, public")
        connection.execute(INITIAL_SCHEMA_SQL)
        if active is not None:
            connection.execute(
                psycopg.sql.SQL(
                    "ALTER TABLE chunks ADD COLUMN embedding vector({}) NOT NULL"
                ).format(psycopg.sql.Literal(active[0]))
            )
        for catalog_query in (_COLUMNS, _CONSTRAINTS):
            expected = connection.execute(
                catalog_query, ("rag_schema_reference",)
            ).fetchall()
            actual = connection.execute(catalog_query, ("public",)).fetchall()
            if actual != expected:
                raise SchemaError(
                    "Unexpected database schema; restore or migrate it before initialisation."
                )
    finally:
        connection.execute("ROLLBACK TO SAVEPOINT schema_reference")
        connection.execute("RELEASE SAVEPOINT schema_reference")


_COLUMNS = """
SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod),
       a.attnotnull, a.attidentity,
       pg_get_expr(d.adbin, d.adrelid)
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_attribute a ON a.attrelid = c.oid
LEFT JOIN pg_attrdef d ON d.adrelid = c.oid AND d.adnum = a.attnum
WHERE n.nspname = %s
  AND c.relname IN ('documents', 'chunks', 'knowledge_base_profile')
  AND a.attnum > 0 AND NOT a.attisdropped
GROUP BY c.relname, a.attname, a.atttypid, a.atttypmod,
         a.attnotnull, a.attidentity, d.adbin, d.adrelid
ORDER BY c.relname, a.attname
"""

_CONSTRAINTS = """
SELECT c.relname, con.conname,
       replace(pg_get_constraintdef(con.oid), 'public.', '')
FROM pg_constraint con
JOIN pg_class c ON c.oid = con.conrelid
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = %s
  AND c.relname IN ('documents', 'chunks', 'knowledge_base_profile')
ORDER BY c.relname, con.conname
"""
