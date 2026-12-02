import os
import subprocess
import sys
from pathlib import Path

import pytest

from rag.storage.database import initialise, transaction


def run_cli(
    database_url: str, args: list[str], endpoint: str, **settings: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "rag", *args],
        env={
            **os.environ,
            "DATABASE_URL": database_url,
            "OLLAMA_BASE_URL": endpoint,
            "EMBEDDING_MODEL": "test:v1",
            "DOCUMENT_PREFIX": "search_document:",
            "QUERY_PREFIX": "search_query:",
            "CHUNK_SIZE": "500",
            "CHUNK_OVERLAP": "75",
            **settings,
        },
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_ingest_restart_search_and_repeat_init(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, state = ollama_server
    state["vectors"] = None
    initialise(database_url)
    for name, text in [
        ("birds", "Birds fly using their wings."),
        ("dogs", "Dogs are loyal pets."),
    ]:
        path = tmp_path / f"{name}.txt"
        path.write_text(text)
        result = run_cli(database_url, ["ingest", str(path)], url)
        assert result.returncode == 0, result.stderr
    result = run_cli(
        database_url, ["search", "How does flight work?", "--top-k", "1"], url
    )
    assert result.returncode == 0, result.stderr
    assert "Birds fly using their wings." in result.stdout
    assert "birds.txt" in result.stdout
    assert "lines 1-1" in result.stdout
    assert "Dogs" not in result.stdout
    assert run_cli(database_url, ["init"], url).returncode == 0
    with transaction(database_url) as connection:
        assert connection.execute(
            "SELECT embedding_dimensions FROM knowledge_base_profile"
        ).fetchone() == (2,)
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (2,)
        assert (
            connection.execute(
                "SELECT 1 FROM information_schema.columns WHERE table_name='chunks' AND column_name='next_embedding'"
            ).fetchone()
            is None
        )


def test_failure_leaves_initial_state(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, state = ollama_server
    initialise(database_url)
    path = tmp_path / "a.txt"
    path.write_text("Birds fly.")
    state["vectors"] = [[0, 0]]
    result = run_cli(database_url, ["ingest", str(path)], url)
    assert result.returncode == 1
    with transaction(database_url) as connection:
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (0,)
        assert connection.execute(
            "SELECT count(*) FROM knowledge_base_profile"
        ).fetchone() == (0,)
        assert (
            connection.execute(
                "SELECT 1 FROM information_schema.columns WHERE table_name='chunks' AND column_name='embedding'"
            ).fetchone()
            is None
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"EMBEDDING_MODEL": "other:v1"},
        {"DOCUMENT_PREFIX": "different:"},
        {"QUERY_PREFIX": "different:"},
    ],
)
def test_profile_drift_fails(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
    settings: dict[str, str],
) -> None:
    url, _, _ = ollama_server
    initialise(database_url)
    path = tmp_path / "a.txt"
    path.write_text("Birds fly.")
    assert run_cli(database_url, ["ingest", str(path)], url).returncode == 0
    result = run_cli(database_url, ["search", "flight"], url, **settings)
    assert result.returncode == 1
    assert "reindex" in result.stderr


def test_repeated_path_and_chunking_drift(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, _ = ollama_server
    initialise(database_url)
    path = tmp_path / "a.txt"
    path.write_text("Birds fly.")
    assert run_cli(database_url, ["ingest", str(path)], url).returncode == 0
    assert run_cli(database_url, ["ingest", str(path)], url).returncode == 1
    other = tmp_path / "b.txt"
    other.write_text("Birds fly.")
    result = run_cli(database_url, ["ingest", str(other)], url, CHUNK_SIZE="501")
    assert result.returncode == 1
    assert "chunk" in result.stderr.lower()
    with transaction(database_url) as connection:
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (1,)


def test_empty_search_needs_no_model(database_url: str) -> None:
    initialise(database_url)
    result = run_cli(database_url, ["search", "anything"], "http://127.0.0.1:1")
    assert result.returncode == 0, result.stderr
    assert "No matching passages" in result.stdout


@pytest.mark.parametrize("args", [["search", " "], ["search", "test", "--top-k", "0"]])
def test_invalid_search(database_url: str, args: list[str]) -> None:
    initialise(database_url)
    result = run_cli(database_url, args, "http://127.0.0.1:1")
    assert result.returncode == 1
    assert "Ollama" not in result.stderr


def test_digest_and_dimension_drift(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, state = ollama_server
    initialise(database_url)
    path = tmp_path / "a.txt"
    path.write_text("Birds fly.")
    assert run_cli(database_url, ["ingest", str(path)], url).returncode == 0
    state["digest"] = "new-digest"
    result = run_cli(database_url, ["search", "flight"], url)
    assert result.returncode == 1
    assert "digest" in result.stderr
    state["digest"] = "test-digest"
    state["vectors"] = [[1.0, 0.0, 0.0]]
    result = run_cli(database_url, ["search", "flight"], url)
    assert result.returncode == 1
    assert "dimensions" in result.stderr


def test_search_ignores_chunking_configuration_drift(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, _ = ollama_server
    initialise(database_url)
    path = tmp_path / "a.txt"
    path.write_text("Birds fly.")
    assert run_cli(database_url, ["ingest", str(path)], url).returncode == 0
    result = run_cli(
        database_url, ["search", "flight", "--top-k", "20"], url, CHUNK_SIZE="501"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("Birds fly.") == 1


def test_inconsistent_initial_state_is_not_reset(database_url: str) -> None:
    initialise(database_url)
    with transaction(database_url) as connection:
        connection.execute("ALTER TABLE chunks ADD COLUMN embedding vector(2) NOT NULL")
    result = run_cli(database_url, ["search", "flight"], "http://127.0.0.1:1")
    assert result.returncode == 1
    assert "Inconsistent" in result.stderr
