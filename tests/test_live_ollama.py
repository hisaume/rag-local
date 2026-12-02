import os
import subprocess
import sys
from pathlib import Path

import pytest

from rag.storage.database import transaction


def test_real_ollama_document_lifecycle(database_url: str, tmp_path: Path) -> None:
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

    skipped = subprocess.run(
        [sys.executable, "-m", "rag", "ingest", str(path)],
        env={**env, "OLLAMA_BASE_URL": "http://127.0.0.1:1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert skipped.returncode == 0, skipped.stderr
    assert skipped.stdout == "Skipped unchanged document 1.\n"
    path.write_text(
        path.read_text().replace("mountain observatory", "riverside science museum")
    )
    updated = subprocess.run(
        [sys.executable, "-m", "rag", "ingest", str(path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert updated.returncode == 0, updated.stderr
    assert updated.stdout == "Updated document 1.\n"
    searched = subprocess.run(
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
    assert searched.returncode == 0, searched.stderr
    assert "riverside science museum" in searched.stdout
    assert "mountain observatory" not in searched.stdout
    listed = subprocess.run(
        [sys.executable, "-m", "rag", "list"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert listed.returncode == 0, listed.stderr
    assert "document 1" in listed.stdout and "town.txt" in listed.stdout
    deleted = subprocess.run(
        [sys.executable, "-m", "rag", "delete", "1"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert deleted.returncode == 0, deleted.stderr
    assert deleted.stdout == "Deleted document 1.\n"
    assert path.is_file()
    searched = subprocess.run(
        [sys.executable, "-m", "rag", "search", "Where is the telescope?"],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert searched.returncode == 0, searched.stderr
    assert searched.stdout == "No matching passages.\n"
    with transaction(database_url) as connection:
        assert connection.execute("SELECT count(*) FROM chunks").fetchone() == (0,)
        assert connection.execute(
            "SELECT embedding_dimensions FROM knowledge_base_profile"
        ).fetchone() == (768,)


def test_real_ollama_mixed_folder(database_url: str, tmp_path: Path) -> None:
    import shutil

    endpoint = os.environ.get("RAG_TEST_OLLAMA_URL")
    if not endpoint:
        pytest.skip("Set RAG_TEST_OLLAMA_URL for real-model retrieval verification")
    fixtures = Path(__file__).parent / "fixtures"
    shutil.copyfile(fixtures / "ordered-pages.pdf", tmp_path / "report.pdf")
    shutil.copyfile(fixtures / "body-tables.docx", tmp_path / "notes.docx")
    (tmp_path / "forest.md").write_text("# Woodland\nRed foxes hunt at dusk.")
    (tmp_path / "weather.txt").write_text("Hurricanes form over warm tropical oceans.")
    env = {
        **os.environ,
        "DATABASE_URL": database_url,
        "OLLAMA_BASE_URL": endpoint,
        "EMBEDDING_MODEL": "nomic-embed-text:v1.5",
        "CHUNK_SIZE": "500",
        "CHUNK_OVERLAP": "75",
        "DOCUMENT_PREFIX": "search_document:",
        "QUERY_PREFIX": "search_query:",
    }

    def run(*args: str) -> str:
        result = subprocess.run(
            [sys.executable, "-m", "rag", *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    run("init")
    assert "Imported: 4" in run("ingest", str(tmp_path))
    for query, reference, evidence in (
        ("Where do tropical cyclones develop?", "weather.txt | document", "lines 1-1"),
        ("When do red foxes hunt?", "forest.md | document", "lines 1-2"),
        (
            "What Unicode examples are shown with café and naïve?",
            "report.pdf | document",
            "pages 1-1",
        ),
        ("What is the merged heading?", "notes.docx | document", "Merged heading"),
    ):
        found = run("search", query, "--top-k", "1")
        assert reference in found, found
        assert evidence in found, found
    assert "Skipped: 4" in run("ingest", str(tmp_path))


def test_real_ollama_grounded_answers(database_url: str, tmp_path: Path) -> None:
    endpoint = os.environ.get("RAG_TEST_OLLAMA_URL")
    if not endpoint:
        pytest.skip("Set RAG_TEST_OLLAMA_URL for real-model answer verification")
    (tmp_path / "schedule.txt").write_text("The repair workshop meets on Thursday.")
    (tmp_path / "venue.md").write_text("The repair workshop meets in room 204.")
    (tmp_path / "parking.txt").write_text("Parking is free after 6 pm.")
    env = {
        **os.environ,
        "DATABASE_URL": database_url,
        "OLLAMA_BASE_URL": endpoint,
        "EMBEDDING_MODEL": "nomic-embed-text:v1.5",
        "GENERATION_MODEL": "qwen3:4b-instruct",
        "CHUNK_SIZE": "500",
        "CHUNK_OVERLAP": "75",
        "DOCUMENT_PREFIX": "search_document:",
        "QUERY_PREFIX": "search_query:",
    }

    def run(*args: str) -> str:
        result = subprocess.run(
            [sys.executable, "-m", "rag", *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    run("init")
    assert "Imported: 3" in run("ingest", str(tmp_path))
    question = "When and where does the repair workshop meet?"
    passages = run("search", question)
    assert "The repair workshop meets on Thursday." in passages
    assert "The repair workshop meets in room 204." in passages
    answer, _, sources = run("ask", question).partition("\nSources:\n")
    assert "thursday" in answer.lower() and "204" in answer, answer
    assert "schedule.txt" in sources and "venue.md" in sources, sources
    assert "parking.txt" not in sources, sources
    assert (
        run("ask", "Who founded the repair workshop?")
        == "Insufficient evidence to answer the question.\n"
    )
