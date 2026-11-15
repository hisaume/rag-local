import os
import subprocess
import sys
from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from rag.storage.database import SchemaError, initialise, transaction


@pytest.fixture
def database_url() -> Iterator[str]:
    admin_url = os.environ.get("RAG_TEST_DATABASE_URL")
    if not admin_url:
        pytest.skip(
            "Set RAG_TEST_DATABASE_URL to run real PostgreSQL integration tests"
        )
    name = f"rag_test_{uuid4().hex}"
    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield make_conninfo(admin_url, dbname=name)
    finally:
        with psycopg.connect(admin_url, autocommit=True) as admin:
            admin.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name))
            )


def test_cli_initialises_and_repeats_without_data_loss(database_url: str) -> None:
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-m", "rag", "init"],
            env={**os.environ, "DATABASE_URL": database_url},
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout == "Database initialised.\n"
        assert result.stderr == ""
        with transaction(database_url) as connection:
            connection.execute(
                "INSERT INTO documents(filename, file_type, source_path, sha256) VALUES ('a.txt', 'txt', '/a', %s) ON CONFLICT DO NOTHING",
                ("a" * 64,),
            )
    with transaction(database_url) as connection:
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (1,)
        assert connection.execute(
            "SELECT count(*) FROM knowledge_base_profile"
        ).fetchone() == (0,)
        assert (
            connection.execute(
                "SELECT 1 FROM information_schema.columns WHERE table_name = 'chunks' AND column_name IN ('embedding', 'next_embedding')"
            ).fetchone()
            is None
        )
        assert connection.execute(
            "SELECT extname FROM pg_extension WHERE extname = 'vector'"
        ).fetchone() == ("vector",)
        assert (
            connection.execute(
                "SELECT 1 FROM pg_namespace WHERE nspname = 'rag_schema_reference'"
            ).fetchone()
            is None
        )


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO documents(filename,file_type,source_path,sha256) VALUES ('x','exe','/x', repeat('a',64))",
        "INSERT INTO documents(filename,file_type,source_path,sha256) VALUES ('x','txt','/x','invalid')",
        "INSERT INTO chunks(document_id,chunk_index,content) VALUES (999,0,'text')",
        "INSERT INTO chunks(document_id,chunk_index,content) VALUES (1,-1,'text')",
        "INSERT INTO chunks(document_id,chunk_index,content) VALUES (1,0,'   ')",
        "INSERT INTO chunks(document_id,chunk_index,content) VALUES (1,0,'duplicate')",
        "INSERT INTO documents(filename,file_type,source_path,sha256) VALUES ('other','txt','/a', repeat('a',64))",
    ],
)
def test_constraints(database_url: str, statement: str) -> None:
    initialise(database_url)
    with transaction(database_url) as connection:
        connection.execute(
            "INSERT INTO documents(filename,file_type,source_path,sha256) VALUES ('a','txt','/a',repeat('a',64))"
        )
        connection.execute(
            "INSERT INTO chunks(document_id,chunk_index,content) VALUES (1,0,'text')"
        )
    with pytest.raises(psycopg.IntegrityError), transaction(database_url) as connection:
        connection.execute(statement)


def test_rollback_and_cascade(database_url: str) -> None:
    initialise(database_url)
    with pytest.raises(RuntimeError), transaction(database_url) as connection:
        connection.execute(
            "INSERT INTO documents(filename,file_type,source_path,sha256) VALUES ('a','txt','/a',repeat('a',64))"
        )
        raise RuntimeError("abort")
    with transaction(database_url) as connection:
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (0,)
        row = connection.execute(
            "INSERT INTO documents(filename,file_type,source_path,sha256) VALUES ('a','txt','/a',repeat('a',64)) RETURNING id"
        ).fetchone()
        assert row is not None
        connection.execute(
            "INSERT INTO chunks(document_id,chunk_index,content) VALUES (%s,0,'text')",
            row,
        )
        connection.execute("DELETE FROM documents")
        assert connection.execute("SELECT count(*) FROM chunks").fetchone() == (0,)


@pytest.mark.parametrize(
    "damage",
    [
        "DROP TABLE chunks",
        "ALTER TABLE documents ADD COLUMN unexpected TEXT",
        "ALTER TABLE documents DROP CONSTRAINT documents_sha256_check",
    ],
)
def test_rejects_schema_drift_without_repairing(database_url: str, damage: str) -> None:
    initialise(database_url)
    with transaction(database_url) as connection:
        connection.execute(damage)
    with pytest.raises(SchemaError):
        initialise(database_url)


def test_unavailable_database_reports_safe_error() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "rag", "init"],
        env={
            **os.environ,
            "DATABASE_URL": "postgresql://private:secret@127.0.0.1:1/rag?connect_timeout=1",
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert "PostgreSQL" in result.stderr
    assert "secret" not in result.stderr
    assert "Traceback" not in result.stderr


def test_missing_extension_is_not_silently_repaired(database_url: str) -> None:
    initialise(database_url)
    with transaction(database_url) as connection:
        connection.execute("DROP EXTENSION vector")
    with pytest.raises(SchemaError):
        initialise(database_url)


def test_failed_initialisation_is_atomic(
    database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rag.storage import database
    from rag.storage.schema import INITIAL_SCHEMA_SQL

    monkeypatch.setattr(
        database, "INITIAL_SCHEMA_SQL", INITIAL_SCHEMA_SQL + "SELECT 1 / 0;"
    )
    with pytest.raises(psycopg.errors.DivisionByZero):
        initialise(database_url)
    with transaction(database_url) as connection:
        assert (
            connection.execute(
                "SELECT 1 FROM information_schema.tables WHERE table_schema = 'public'"
            ).fetchone()
            is None
        )
        assert (
            connection.execute(
                "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
            is None
        )


def test_concurrent_initialisation(database_url: str) -> None:
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(initialise, [database_url, database_url]))
    with transaction(database_url) as connection:
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (0,)
