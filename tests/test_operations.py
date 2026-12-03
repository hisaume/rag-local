import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from rag.storage.database import initialise, transaction


def run_cli(
    database_url: str, endpoint: str, *args: str, **settings: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "rag", *args],
        env={
            **os.environ,
            "DATABASE_URL": database_url,
            "OLLAMA_BASE_URL": endpoint,
            "EMBEDDING_MODEL": "test:v1",
            "GENERATION_MODEL": "test:v1",
            "DOCUMENT_PREFIX": "",
            "QUERY_PREFIX": "",
            "CHUNK_SIZE": "500",
            "CHUNK_OVERLAP": "75",
            **settings,
        },
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_status_reports_database_when_ollama_is_unavailable(database_url: str) -> None:
    missing = run_cli(database_url, "http://127.0.0.1:1", "status")
    assert missing.returncode == 0, missing.stderr
    assert "Collection: not initialized" in missing.stdout

    initialise(database_url)
    result = run_cli(database_url, "http://127.0.0.1:1", "status", CHUNK_SIZE="invalid")
    assert result.returncode == 0, result.stderr
    assert "PostgreSQL: available" in result.stdout
    assert "Ollama: unavailable" in result.stdout
    assert "Documents: 0 | Chunks: 0" in result.stdout
    assert "Active embedding: none" in result.stdout
    assert "CHUNK_SIZE" in result.stdout


def test_reindex_keeps_reads_available_and_swaps_profile_atomically(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    endpoint, _, state = ollama_server
    state["new_model"] = True
    initialise(database_url)
    path = tmp_path / "birds.txt"
    path.write_text("Birds fly.")
    assert run_cli(database_url, endpoint, "ingest", str(path)).returncode == 0
    path.unlink()
    with transaction(database_url) as connection:
        before = connection.execute(
            "SELECT id, document_id, chunk_index, content, metadata FROM chunks"
        ).fetchall()

    entered, resume = Event(), Event()

    def pause(body: dict[str, object]) -> None:
        if body["model"] == "test:v2":
            entered.set()
            assert resume.wait(12)

    state["embed_hook"] = pause
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            run_cli,
            database_url,
            endpoint,
            "reindex",
            "--embedding-model",
            "test:v2",
            DOCUMENT_PREFIX="passage:",
            QUERY_PREFIX="query:",
            CHUNK_SIZE="invalid",
        )
        try:
            assert entered.wait(5), future.result(timeout=1).stderr
            report = run_cli(database_url, endpoint, "status")
            assert "Reindex: in progress" in report.stdout
            assert "Active embedding: test:v1 | 2 dimensions" in report.stdout
            assert (
                "Birds fly."
                in run_cli(database_url, endpoint, "search", "birds").stdout
            )
            assert "birds.txt" in run_cli(database_url, endpoint, "list").stdout
            path.write_text("Birds swim.")
            for args in (
                ("delete", "1"),
                ("ingest", str(path)),
                ("init",),
                ("reindex", "--embedding-model", "test:v2"),
            ):
                blocked = run_cli(database_url, endpoint, *args)
                assert blocked.returncode == 1 and "in progress" in blocked.stderr
        finally:
            resume.set()
        migrated = future.result(timeout=15)

    assert migrated.returncode == 0, migrated.stderr
    assert "Reindexed 1 chunks" in migrated.stdout
    with transaction(database_url) as connection:
        assert (
            connection.execute(
                "SELECT id, document_id, chunk_index, content, metadata FROM chunks"
            ).fetchall()
            == before
        )
        assert connection.execute(
            "SELECT embedding_model, embedding_dimensions, document_prefix, query_prefix, chunk_size FROM knowledge_base_profile"
        ).fetchone() == ("test:v2", 3, "passage:", "query:", 500)
        assert connection.execute("SELECT embedding::text FROM chunks").fetchone() == (
            "[1,0,0]",
        )
    initialise(database_url)
    old = run_cli(database_url, endpoint, "search", "birds")
    assert old.returncode == 1 and "profile mismatch" in old.stderr
    new = run_cli(
        database_url,
        endpoint,
        "search",
        "birds",
        EMBEDDING_MODEL="test:v2",
        DOCUMENT_PREFIX="passage:",
        QUERY_PREFIX="query:",
    )
    assert (
        new.returncode == 0
        and "birds.txt | document 1 | chunk 0 | lines 1-1" in new.stdout
    )


@pytest.mark.parametrize("failure", ["embedding", "promotion"])
def test_failed_reindex_leaves_the_previous_collection_usable(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
    failure: str,
) -> None:
    endpoint, _, state = ollama_server
    state["new_model"] = True
    initialise(database_url)
    path = tmp_path / "birds.txt"
    path.write_text("Birds fly.")
    assert run_cli(database_url, endpoint, "ingest", str(path)).returncode == 0
    if failure == "embedding":
        state["new_vectors"] = [[0, 0, 0]]
    else:
        with transaction(database_url) as connection:
            connection.execute("""
                CREATE FUNCTION reject_reindex_update() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN RAISE EXCEPTION 'forced promotion failure'; END;
                $$;
                CREATE TRIGGER reject_reindex_update BEFORE UPDATE ON chunks
                    FOR EACH ROW EXECUTE FUNCTION reject_reindex_update();
                """)

    failed = run_cli(database_url, endpoint, "reindex", "--embedding-model", "test:v2")

    assert failed.returncode == 1 and "Could not reindex" in failed.stderr
    assert "Birds fly." in run_cli(database_url, endpoint, "search", "birds").stdout
    assert "Reindex: idle" in run_cli(database_url, endpoint, "status").stdout
    initialise(database_url)
    if failure == "embedding":
        del state["new_vectors"]
    else:
        with transaction(database_url) as connection:
            connection.execute("DROP TRIGGER reject_reindex_update ON chunks")
    result = run_cli(database_url, endpoint, "reindex", "--embedding-model", "test:v2")
    assert result.returncode == 0, result.stderr


def test_reindex_distinguishes_unprofiled_and_previously_populated_collections(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    endpoint, requests, state = ollama_server
    initialise(database_url)
    result = run_cli(
        database_url, "http://127.0.0.1:1", "reindex", "--embedding-model", "test:v2"
    )
    assert result.returncode == 0 and "first import" in result.stdout
    path = tmp_path / "birds.txt"
    path.write_text("Birds fly.")
    assert run_cli(database_url, endpoint, "ingest", str(path)).returncode == 0
    assert run_cli(database_url, endpoint, "delete", "1").returncode == 0
    state["new_model"] = True
    requests.clear()

    result = run_cli(database_url, endpoint, "reindex", "--embedding-model", "test:v2")

    assert result.returncode == 0, result.stderr
    assert "Reindexed 0 chunks" in result.stdout
    assert len(requests) == 1 and requests[0]["model"] == "test:v2"
    report = run_cli(
        database_url, endpoint, "status", EMBEDDING_MODEL="test:v2", CHUNK_SIZE="700"
    )
    assert "Documents: 0 | Chunks: 0" in report.stdout
    assert "Active embedding: test:v2 | 3 dimensions" in report.stdout
    assert "Search profile: compatible" in report.stdout
    assert "Ingest profile: incompatible (chunking settings differ" in report.stdout


def test_search_started_before_promotion_rejects_a_stale_query_vector(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    endpoint, _, state = ollama_server
    state["new_model"] = True
    initialise(database_url)
    path = tmp_path / "birds.txt"
    path.write_text("Birds fly.")
    assert run_cli(database_url, endpoint, "ingest", str(path)).returncode == 0
    entered, resume = Event(), Event()

    def pause(body: dict[str, object]) -> None:
        if body["model"] == "test:v1":
            entered.set()
            assert resume.wait(12)

    state["embed_hook"] = pause
    with ThreadPoolExecutor(max_workers=1) as executor:
        search = executor.submit(run_cli, database_url, endpoint, "search", "birds")
        try:
            assert entered.wait(5), search.result(timeout=1).stderr
            result = run_cli(
                database_url, endpoint, "reindex", "--embedding-model", "test:v2"
            )
            assert result.returncode == 0, result.stderr
        finally:
            resume.set()
        stale = search.result(timeout=15)

    assert stale.returncode == 1
    assert "Active embedding profile changed during search" in stale.stderr
    assert stale.stdout == ""
