import json
import os
import subprocess
import sys
from pathlib import Path
from struct import unpack_from
from zipfile import ZipFile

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


def test_ask_searches_once_and_resolves_two_passage_citations(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, requests, state = ollama_server
    initialise(database_url)
    (tmp_path / "day.txt").write_text("The repair workshop meets on Thursday.")
    (tmp_path / "room.txt").write_text("The repair workshop meets in room 204.")
    assert run_cli(database_url, ["ingest", str(tmp_path)], url).returncode == 0
    requests.clear()
    state["chat_reply"] = {
        "status": "answered",
        "answer": "The repair workshop meets on Thursday in room 204.",
        "citation_ids": [2, 1, 2],
    }
    question = "When and where is the repair workshop?"

    result = run_cli(database_url, ["ask", question], url, GENERATION_MODEL="test-chat")

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "The repair workshop meets on Thursday in room 204.",
        "",
        "Sources:",
        "- room.txt | document 2 | chunk 0 | lines 1-1",
        "- day.txt | document 1 | chunk 0 | lines 1-1",
    ]
    query, chat = requests
    assert query["input"] == [f"search_query: {question}"]
    assert chat["model"] == "test-chat"
    assert chat["stream"] is False
    messages = chat["messages"]
    assert isinstance(messages, list)
    assert json.loads(messages[1]["content"]) == {
        "question": question,
        "passages": [
            {"id": 1, "text": "The repair workshop meets on Thursday."},
            {"id": 2, "text": "The repair workshop meets in room 204."},
        ],
    }


def test_ask_with_empty_collection_does_not_call_ollama(database_url: str) -> None:
    initialise(database_url)

    result = run_cli(database_url, ["ask", "What happened?"], "http://127.0.0.1:1")

    assert result.returncode == 0, result.stderr
    assert result.stdout == "Insufficient evidence to answer the question.\n"


def test_ask_rejects_oversized_question_before_retrieval() -> None:
    result = run_cli(
        "postgresql://127.0.0.1:1/rag", ["ask", "😀" * 100], "http://127.0.0.1:1"
    )

    assert result.returncode == 1
    assert "Question is too long" in result.stderr


def test_ask_skips_whole_passages_that_exceed_the_budget(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, requests, state = ollama_server
    initialise(database_url)
    settings = {"CHUNK_SIZE": "8000"}
    oversized = tmp_path / "a-long.txt"
    oversized.write_text("Word " * 1250)
    assert (
        run_cli(database_url, ["ingest", str(oversized)], url, **settings).returncode
        == 0
    )
    requests.clear()

    result = run_cli(database_url, ["ask", "When?"], url, **settings)

    assert result.returncode == 0, result.stderr
    assert result.stdout == "Insufficient evidence to answer the question.\n"
    assert len(requests) == 1
    valid = tmp_path / "b-short.txt"
    valid.write_text("The workshop meets on Thursday.")
    assert (
        run_cli(database_url, ["ingest", str(valid)], url, **settings).returncode == 0
    )
    state["chat_reply"] = {
        "status": "answered",
        "answer": "Thursday.",
        "citation_ids": [1],
    }

    result = run_cli(database_url, ["ask", "When?"], url, **settings)

    assert result.returncode == 0, result.stderr
    assert "b-short.txt | document 2 | chunk 0" in result.stdout
    messages = requests[-1]["messages"]
    assert isinstance(messages, list)
    assert json.loads(messages[1]["content"])["passages"] == [
        {"id": 1, "text": "The workshop meets on Thursday."}
    ]


@pytest.mark.parametrize(
    ("reply", "done_reason", "diagnostic"),
    [
        (
            {"status": "insufficient_evidence", "answer": "", "citation_ids": []},
            "stop",
            "",
        ),
        (
            {"status": "answered", "answer": "Thursday.", "citation_ids": [2]},
            "stop",
            "outside the supplied evidence",
        ),
        (
            {"status": "answered", "answer": "Thursday.", "citation_ids": [True]},
            "stop",
            "invalid answer response",
        ),
        (
            {"status": "answered", "answer": "Thursday.", "citation_ids": []},
            "stop",
            "invalid answer response",
        ),
        (
            {
                "status": "insufficient_evidence",
                "answer": "Thursday.",
                "citation_ids": [],
            },
            "stop",
            "invalid answer response",
        ),
        (
            {"status": "answered", "answer": "Thursday.", "citation_ids": [1]},
            "length",
            "did not finish",
        ),
        (None, "stop", "Ollama request failed"),
    ],
)
def test_ask_distinguishes_insufficient_evidence_from_generation_errors(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
    reply: object,
    done_reason: str,
    diagnostic: str,
) -> None:
    url, _, state = ollama_server
    initialise(database_url)
    path = tmp_path / "workshop.txt"
    path.write_text("The workshop meets on Thursday.")
    assert run_cli(database_url, ["ingest", str(path)], url).returncode == 0
    state.update(chat_reply=reply, chat_done_reason=done_reason)

    result = run_cli(database_url, ["ask", "Who founded the workshop?"], url)

    if diagnostic:
        assert result.returncode == 1
        assert diagnostic in result.stderr
        assert result.stdout == ""
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout == "Insufficient evidence to answer the question.\n"
    searched = run_cli(database_url, ["search", "workshop"], url, GENERATION_MODEL="")
    assert searched.returncode == 0, searched.stderr
    assert "The workshop meets on Thursday." in searched.stdout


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


def test_unchanged_path_and_chunking_drift(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, _ = ollama_server
    initialise(database_url)
    path = tmp_path / "a.txt"
    path.write_text("Birds fly.")
    assert run_cli(database_url, ["ingest", str(path)], url).returncode == 0
    assert run_cli(database_url, ["ingest", str(path)], url).returncode == 0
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


def test_maintenance_lifecycle(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, requests, state = ollama_server
    state["vectors"] = None
    initialise(database_url)
    path = tmp_path / "facts.txt"
    path.write_text("Birds fly over the lake.\n" * 100)
    imported = run_cli(database_url, ["ingest", str(path)], url)
    assert imported.returncode == 0, imported.stderr
    assert imported.stdout == "Imported document 1.\n"
    with transaction(database_url) as connection:
        before = connection.execute(
            "SELECT id,sha256,created_at,updated_at FROM documents"
        ).fetchone()
        old_chunks = connection.execute(
            "SELECT id,content FROM chunks ORDER BY chunk_index"
        ).fetchall()
    assert len(old_chunks) > 1
    calls = len(requests)
    skipped = run_cli(database_url, ["ingest", str(path)], "http://127.0.0.1:1")
    assert skipped.returncode == 0, skipped.stderr
    assert skipped.stdout == "Skipped unchanged document 1.\n"
    assert len(requests) == calls
    with transaction(database_url) as connection:
        assert (
            connection.execute(
                "SELECT id,sha256,created_at,updated_at FROM documents"
            ).fetchone()
            == before
        )
        assert (
            connection.execute(
                "SELECT id,content FROM chunks ORDER BY chunk_index"
            ).fetchall()
            == old_chunks
        )
    path.write_text("Dogs sleep at home.")
    updated = run_cli(database_url, ["ingest", str(path)], url)
    assert updated.returncode == 0, updated.stderr
    assert updated.stdout == "Updated document 1.\n"
    with transaction(database_url) as connection:
        after = connection.execute(
            "SELECT id,sha256,created_at,updated_at FROM documents"
        ).fetchone()
        assert before is not None and after is not None
        assert (after[0], after[2]) == (before[0], before[2])
        assert after[1] != before[1]
        assert after[3] != before[3]
        assert connection.execute(
            "SELECT chunk_index,content FROM chunks"
        ).fetchall() == [(0, "Dogs sleep at home.")]
    searched = run_cli(database_url, ["search", "pets"], url)
    assert searched.returncode == 0, searched.stderr
    assert "Dogs sleep at home." in searched.stdout
    assert "Birds" not in searched.stdout
    listed = run_cli(
        database_url,
        ["list"],
        "http://127.0.0.1:1",
        EMBEDDING_MODEL="unavailable",
        CHUNK_SIZE="invalid",
    )
    assert listed.returncode == 0, listed.stderr
    assert "facts.txt" in listed.stdout
    assert "document 1" in listed.stdout
    assert "chunks 1" in listed.stdout
    assert str(path.resolve()) in listed.stdout
    deleted = run_cli(
        database_url,
        ["delete", "1"],
        "http://127.0.0.1:1",
        EMBEDDING_MODEL="unavailable",
        CHUNK_SIZE="invalid",
    )
    assert deleted.returncode == 0, deleted.stderr
    assert deleted.stdout == "Deleted document 1.\n"
    assert path.read_text() == "Dogs sleep at home."
    with transaction(database_url) as connection:
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM chunks").fetchone() == (0,)
        assert connection.execute(
            "SELECT embedding_dimensions FROM knowledge_base_profile"
        ).fetchone() == (2,)
        assert connection.execute(
            "SELECT format_type(atttypid,atttypmod) FROM pg_attribute WHERE attrelid='chunks'::regclass AND attname='embedding'"
        ).fetchone() == ("vector(2)",)
    assert "No documents" in run_cli(database_url, ["list"], url).stdout


def test_failed_replacement_keeps_previous_searchable_version(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, requests, state = ollama_server
    initialise(database_url)
    path = tmp_path / "facts.txt"
    path.write_text("Birds fly.")
    assert run_cli(database_url, ["ingest", str(path)], url).returncode == 0
    with transaction(database_url) as connection:
        before = connection.execute("SELECT * FROM documents").fetchall()
        chunks = connection.execute("SELECT * FROM chunks").fetchall()
    path.write_text("Dogs sleep.")
    calls = len(requests)
    state["vectors"] = [[0, 0]]
    failed = run_cli(database_url, ["ingest", str(path)], url)
    assert failed.returncode == 1
    assert "zero embedding" in failed.stderr
    assert len(requests) == calls + 1
    with transaction(database_url) as connection:
        assert connection.execute("SELECT * FROM documents").fetchall() == before
        assert connection.execute("SELECT * FROM chunks").fetchall() == chunks
    state["vectors"] = [[1, 0]]
    searched = run_cli(database_url, ["search", "flight"], url)
    assert searched.returncode == 0, searched.stderr
    assert "Birds fly." in searched.stdout
    assert "Dogs sleep." not in searched.stdout


@pytest.mark.parametrize(
    "identifier", ["0", "-1", "9223372036854775808", "not-an-id", "123"]
)
def test_delete_rejects_invalid_or_unknown_id(
    database_url: str, identifier: str
) -> None:
    initialise(database_url)
    result = run_cli(database_url, ["delete", identifier], "http://127.0.0.1:1")
    assert result.returncode != 0
    assert result.stdout == ""
    assert "Traceback" not in result.stderr
    assert "PostgreSQL" not in result.stderr


def test_empty_list_and_unknown_delete(database_url: str) -> None:
    initialise(database_url)
    listed = run_cli(database_url, ["list"], "http://127.0.0.1:1")
    assert listed.returncode == 0, listed.stderr
    assert listed.stdout == "No documents.\n"
    result = run_cli(database_url, ["delete", "123"], "http://127.0.0.1:1")
    assert result.returncode == 1
    assert "Unknown document ID" in result.stderr


def test_same_bytes_and_filename_at_different_paths_remain_separate(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, _ = ollama_server
    initialise(database_url)
    paths = [tmp_path / folder / "facts.txt" for folder in ("first", "second")]
    for path in paths:
        path.parent.mkdir()
        path.write_text("Birds fly.")
        result = run_cli(database_url, ["ingest", str(path)], url)
        assert result.returncode == 0, result.stderr
        assert "Imported" in result.stdout
    listed = run_cli(database_url, ["list"], url)
    assert listed.returncode == 0, listed.stderr
    assert str(paths[0]) in listed.stdout and str(paths[1]) in listed.stdout
    assert run_cli(database_url, ["delete", "1"], url).returncode == 0
    repeated = run_cli(database_url, ["delete", "1"], url)
    assert repeated.returncode == 1
    assert "Unknown document ID" in repeated.stderr
    with transaction(database_url) as connection:
        assert connection.execute("SELECT id FROM documents").fetchall() == [(2,)]
        assert connection.execute("SELECT document_id FROM chunks").fetchall() == [(2,)]
    assert all(path.is_file() for path in paths)


def test_search_after_last_deletion_needs_no_ollama(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, _ = ollama_server
    initialise(database_url)
    path = tmp_path / "facts.txt"
    path.write_text("Birds fly.")
    assert run_cli(database_url, ["ingest", str(path)], url).returncode == 0
    with transaction(database_url) as connection:
        retained = connection.execute("SELECT * FROM knowledge_base_profile").fetchall()
    assert run_cli(database_url, ["delete", "1"], url).returncode == 0
    result = run_cli(database_url, ["search", "flight"], "http://127.0.0.1:1")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "No matching passages.\n"
    with transaction(database_url) as connection:
        assert (
            connection.execute("SELECT * FROM knowledge_base_profile").fetchall()
            == retained
        )


def test_previous_chunker_profile_is_not_silently_upgraded(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, _ = ollama_server
    initialise(database_url)
    path = tmp_path / "facts.txt"
    path.write_text("Birds fly.")
    assert run_cli(database_url, ["ingest", str(path)], url).returncode == 0
    with transaction(database_url) as connection:
        connection.execute(
            "UPDATE knowledge_base_profile SET chunker_id=replace(chunker_id, 'boundaries-v2', 'boundaries-v1')"
        )
        legacy = connection.execute("SELECT * FROM knowledge_base_profile").fetchall()
    searched = run_cli(database_url, ["search", "flight"], url)
    assert searched.returncode == 0, searched.stderr
    assert "Birds fly." in searched.stdout
    path.write_text("Dogs sleep.")
    rejected = run_cli(database_url, ["ingest", str(path)], url)
    assert rejected.returncode == 1
    assert "Chunking profile mismatch" in rejected.stderr
    with transaction(database_url) as connection:
        assert (
            connection.execute("SELECT * FROM knowledge_base_profile").fetchall()
            == legacy
        )
        assert connection.execute("SELECT content FROM chunks").fetchall() == [
            ("Birds fly.",)
        ]


def test_markdown_source_reference(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, _ = ollama_server
    initialise(database_url)
    path = tmp_path / "birds.MD"
    path.write_bytes(b"# Birds\r\n\r\nBirds fly.\r\n")
    imported = run_cli(database_url, ["ingest", str(path)], url)
    assert imported.returncode == 0, imported.stderr
    searched = run_cli(database_url, ["search", "flight"], url)
    assert searched.returncode == 0, searched.stderr
    assert "birds.MD" in searched.stdout and "lines 1-3" in searched.stdout
    assert "# Birds" in searched.stdout
    with transaction(database_url) as connection:
        assert connection.execute("SELECT file_type FROM documents").fetchone() == (
            "md",
        )
        connection.execute(
            'UPDATE chunks SET metadata = \'{"line_start": 1, "line_end": 3}\''
        )
    assert run_cli(database_url, ["search", "flight"], url).stdout == searched.stdout


def test_folder_import_reports_outcomes_and_keeps_previous_version(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    from shutil import copyfile

    url, _, state = ollama_server
    state["vectors"] = None
    initialise(database_url)
    folder = tmp_path / "docs"
    folder.mkdir()
    nested = folder / "nested"
    nested.mkdir()
    fixtures = Path(__file__).parent / "fixtures"
    copyfile(fixtures / "ordered-pages.pdf", nested / "report.pdf")
    copyfile(fixtures / "body-tables.docx", folder / "notes.docx")
    text = folder / "first.txt"
    text.write_text("Birds fly.")
    (folder / "alias.txt").symlink_to(text)
    (nested / "cycle").symlink_to(folder, target_is_directory=True)
    (folder / "second.md").write_text("# Birds")
    (folder / "unsupported.csv").write_text("ignore this")
    (nested / "bad.pdf").write_bytes(b"broken")
    first = run_cli(database_url, ["ingest", str(folder)], url)
    assert first.returncode == 1
    assert "Imported: 4 | Updated: 0 | Skipped: 1 | Failed: 1" in first.stdout
    assert "bad.pdf" in first.stderr and "Page 2" in first.stderr
    text.write_bytes(b"\xff")
    (folder / "second.md").write_text("# Updated birds")
    (nested / "report.pdf").unlink()
    second = run_cli(database_url, ["ingest", str(folder)], url)
    assert second.returncode == 1
    assert "Imported: 0 | Updated: 1 | Skipped: 2 | Failed: 2" in second.stdout
    with transaction(database_url) as connection:
        assert connection.execute(
            "SELECT filename FROM documents ORDER BY filename"
        ).fetchall() == [
            ("first.txt",),
            ("notes.docx",),
            ("report.pdf",),
            ("second.md",),
        ]
        assert connection.execute(
            "SELECT c.content FROM chunks c JOIN documents d ON d.id=c.document_id WHERE d.filename='first.txt'"
        ).fetchone() == ("Birds fly.",)


def test_folder_import_continues_after_docx_decompression_failure(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, _ = ollama_server
    initialise(database_url)
    fixture = Path(__file__).parent / "fixtures" / "body-tables.docx"
    data = bytearray(fixture.read_bytes())
    with ZipFile(fixture) as archive:
        header = archive.getinfo("word/document.xml").header_offset
    name_length, extra_length = unpack_from("<HH", data, header + 26)
    compressed_data = header + 30 + name_length + extra_length
    # Set the DEFLATE block type to the reserved value (binary 11).
    data[compressed_data] |= 0b110
    (tmp_path / "a-corrupt.docx").write_bytes(data)
    (tmp_path / "b-valid.txt").write_text("Birds fly.")

    result = run_cli(database_url, ["ingest", str(tmp_path)], url)

    assert result.returncode == 1
    assert "Imported: 1 | Updated: 0 | Skipped: 0 | Failed: 1" in result.stdout
    assert "a-corrupt.docx" in result.stderr and "Cannot parse DOCX" in result.stderr
    with transaction(database_url) as connection:
        assert connection.execute("SELECT filename FROM documents").fetchall() == [
            ("b-valid.txt",)
        ]


def test_folder_service_failure_aborts_with_completed_totals(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, _ = ollama_server
    initialise(database_url)
    first = tmp_path / "a.txt"
    first.write_text("Birds fly.")
    assert run_cli(database_url, ["ingest", str(first)], url).returncode == 0
    for name in ("b.txt", "c.txt"):
        (tmp_path / name).write_text("A new document.")
    result = run_cli(database_url, ["ingest", str(tmp_path)], "http://127.0.0.1:1")
    assert result.returncode == 1
    assert "Imported: 0 | Updated: 0 | Skipped: 1 | Failed: 0" in result.stdout
    assert "b.txt" in result.stderr and "Ollama" in result.stderr
    assert "c.txt" not in result.stdout + result.stderr
