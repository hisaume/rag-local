import os
import subprocess
import sys
from pathlib import Path

import pytest

from rag.storage.database import transaction


def test_real_ollama_cli_search(database_url: str, tmp_path: Path) -> None:
    endpoint = os.environ.get("RAG_TEST_OLLAMA_URL")
    if not endpoint:
        pytest.skip("Set RAG_TEST_OLLAMA_URL for real-model retrieval verification")
    path = tmp_path / "town.txt"
    path.write_text(
        "Mira keeps her telescope in the mountain observatory. She visits it to watch distant galaxies and planets.\n\n"
        "The bakery sells fresh bread and apple pies. Its ovens are cleaned every Friday evening.\n\n"
        "The swimming pool closes in December. Visitors need a ticket and a swimming cap.\n"
    )
    env = {
        **os.environ,
        "DATABASE_URL": database_url,
        "OLLAMA_BASE_URL": endpoint,
        "EMBEDDING_MODEL": "nomic-embed-text:v1.5",
        "CHUNK_SIZE": "30",
        "CHUNK_OVERLAP": "5",
        "DOCUMENT_PREFIX": "search_document:",
        "QUERY_PREFIX": "search_query:",
    }
    for args in [["init"], ["ingest", str(path)], ["init"]]:
        result = subprocess.run(
            [sys.executable, "-m", "rag", *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert result.returncode == 0, result.stderr
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "rag",
            "search",
            "Where does Mira store her astronomy equipment?",
            "--top-k",
            "1",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "mountain observatory" in result.stdout
    assert "town.txt" in result.stdout
    assert "lines 1-1" in result.stdout
    with transaction(database_url) as connection:
        assert connection.execute(
            "SELECT embedding_dimensions FROM knowledge_base_profile"
        ).fetchone() == (768,)
        row = connection.execute("SELECT count(*) FROM chunks").fetchone()
        assert row is not None and isinstance(row[0], int) and row[0] >= 3
