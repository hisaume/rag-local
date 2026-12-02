from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg
import pytest
from psycopg.types.json import Jsonb

from rag.documents.loaders import extract_document, read_source
from rag.domain import (
    Chunk,
    ChunkingProfile,
    EmbeddingProfile,
    RagError,
    SourceLocation,
)
from rag.storage import repository
from rag.storage.database import initialise, transaction


def desired(dimensions: int = 2) -> repository.Profile:
    return repository.Profile(
        EmbeddingProfile("test:v1", "digest", dimensions, "doc:", "query:"),
        ChunkingProfile(500, 75, "test-chunker"),
    )


def test_failed_write_rolls_back_column_profile_and_records(
    database_url: str, tmp_path: Path
) -> None:
    initialise(database_url)
    path = tmp_path / "a.txt"
    path.write_text("Birds fly.")
    with pytest.raises(psycopg.Error):
        repository.store(
            database_url,
            extract_document(read_source(path)),
            [Chunk("Birds fly.", SourceLocation("line", 1, 1))],
            [[1.0]],
            desired(),
        )
    with repository.collection(database_url) as connection:
        assert repository.profile(connection) is None
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (0,)


def test_competing_first_imports(database_url: str, tmp_path: Path) -> None:
    initialise(database_url)
    paths = [tmp_path / "a.txt", tmp_path / "b.txt"]
    for path in paths:
        path.write_text("Birds fly.")

    def store(path: Path) -> int:
        return repository.store(
            database_url,
            extract_document(read_source(path)),
            [Chunk("Birds fly.", SourceLocation("line", 1, 1))],
            [[1.0, 0.0]],
            desired(),
        ).document_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(store, paths))
    assert len(set(ids)) == 2
    with transaction(database_url) as connection:
        assert connection.execute(
            "SELECT count(*) FROM knowledge_base_profile"
        ).fetchone() == (1,)
        assert connection.execute("SELECT count(*) FROM chunks").fetchone() == (2,)


def test_last_deletion_keeps_profile(database_url: str, tmp_path: Path) -> None:
    initialise(database_url)
    path = tmp_path / "a.txt"
    path.write_text("Birds fly.")
    repository.store(
        database_url,
        extract_document(read_source(path)),
        [Chunk("Birds fly.", SourceLocation("line", 1, 1))],
        [[1.0, 0.0]],
        desired(),
    )
    with transaction(database_url) as connection:
        connection.execute("DELETE FROM documents")
    with repository.collection(database_url) as connection:
        assert repository.profile(connection) == desired()


def test_incompatible_second_import_preserves_active_collection(
    database_url: str, tmp_path: Path
) -> None:
    initialise(database_url)
    for name, dimensions in [("a", 2), ("b", 3)]:
        path = tmp_path / f"{name}.txt"
        path.write_text("Birds fly.")
        if dimensions == 2:
            repository.store(
                database_url,
                extract_document(read_source(path)),
                [Chunk("Birds fly.", SourceLocation("line", 1, 1))],
                [[1.0, 0.0]],
                desired(),
            )
        else:
            with pytest.raises(RagError):
                repository.store(
                    database_url,
                    extract_document(read_source(path)),
                    [Chunk("Birds fly.", SourceLocation("line", 1, 1))],
                    [[1.0, 0.0, 0.0]],
                    desired(3),
                )
    with repository.collection(database_url) as connection:
        assert repository.profile(connection) == desired()
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (1,)


def test_database_error_during_replacement_restores_all_records(
    database_url: str, tmp_path: Path
) -> None:
    initialise(database_url)
    path = tmp_path / "facts.txt"
    path.write_text("Birds fly.")
    original = repository.store(
        database_url,
        extract_document(read_source(path)),
        [Chunk("Birds fly.", SourceLocation("line", 1, 1))],
        [[1.0, 0.0]],
        desired(),
    )
    with repository.collection(database_url) as connection:
        expected = repository.document_version(connection, str(path))
        connection.execute(
            "UPDATE documents SET metadata=%s", (Jsonb({"note": "keep"}),)
        )
        before = connection.execute("SELECT * FROM documents").fetchall()
        old_chunks = connection.execute("SELECT * FROM chunks").fetchall()
    path.write_text("Dogs sleep.")
    with pytest.raises(psycopg.Error):
        repository.store(
            database_url,
            extract_document(read_source(path)),
            [Chunk("Dogs sleep.", SourceLocation("line", 1, 1))],
            [[1.0]],
            desired(),
            expected=expected,
        )
    with repository.collection(database_url) as connection:
        assert connection.execute("SELECT * FROM documents").fetchall() == before
        assert connection.execute("SELECT * FROM chunks").fetchall() == old_chunks
        assert repository.document_version(connection, str(path)) == expected
        assert repository.profile(connection) == desired()
    assert original.document_id == 1


def test_delete_during_preparation_does_not_resurrect_document(
    database_url: str, tmp_path: Path
) -> None:
    initialise(database_url)
    path = tmp_path / "facts.txt"
    path.write_text("Birds fly.")
    original = repository.store(
        database_url,
        extract_document(read_source(path)),
        [Chunk("Birds fly.", SourceLocation("line", 1, 1))],
        [[1.0, 0.0]],
        desired(),
    )
    with repository.collection(database_url) as connection:
        expected = repository.document_version(connection, str(path))
    path.write_text("Dogs sleep.")
    prepared = extract_document(read_source(path))
    repository.delete_document(database_url, original.document_id)
    with pytest.raises(RagError, match="changed or was deleted"):
        repository.store(
            database_url,
            prepared,
            [Chunk("Dogs sleep.", SourceLocation("line", 1, 1))],
            [[0.0, 1.0]],
            desired(),
            expected=expected,
        )
    assert repository.list_documents(database_url) == []
    with repository.collection(database_url) as connection:
        assert repository.profile(connection) == desired()


def test_concurrent_updates_do_not_overwrite_each_other(
    database_url: str, tmp_path: Path
) -> None:
    initialise(database_url)
    path = tmp_path / "facts.txt"
    path.write_text("Birds fly.")
    repository.store(
        database_url,
        extract_document(read_source(path)),
        [Chunk("Birds fly.", SourceLocation("line", 1, 1))],
        [[1.0, 0.0]],
        desired(),
    )
    with repository.collection(database_url) as connection:
        expected = repository.document_version(connection, str(path))
    path.write_text("Dogs sleep.")
    first = extract_document(read_source(path))
    path.write_text("Cats run.")
    second = extract_document(read_source(path))

    def save(index: int) -> str:
        document = (first, second)[index]
        try:
            return repository.store(
                database_url,
                document,
                [Chunk(document.sections[0].text, SourceLocation("line", 1, 1))],
                [[0.0, 1.0]],
                desired(),
                expected=expected,
            ).status
        except RagError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(save, [0, 1]))
    assert sorted(outcomes) == ["conflict", "updated"]
    with transaction(database_url) as connection:
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (1,)
        stored = connection.execute("SELECT content FROM chunks").fetchone()
        assert stored in [("Dogs sleep.",), ("Cats run.",)]


def test_same_content_imports_converge(database_url: str, tmp_path: Path) -> None:
    initialise(database_url)
    path = tmp_path / "facts.txt"
    path.write_text("Birds fly.")
    document = extract_document(read_source(path))

    def save(_: int) -> str:
        return repository.store(
            database_url,
            document,
            [Chunk(document.sections[0].text, SourceLocation("line", 1, 1))],
            [[1.0, 0.0]],
            desired(),
        ).status

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(save, [0, 1]))
    assert sorted(outcomes) == ["imported", "skipped"]
    with transaction(database_url) as connection:
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (1,)
        assert connection.execute("SELECT count(*) FROM chunks").fetchone() == (1,)


def test_aba_updates_reject_an_older_prepared_import(
    database_url: str, tmp_path: Path
) -> None:
    initialise(database_url)
    path = tmp_path / "facts.txt"
    path.write_text("Original content.")
    repository.store(
        database_url,
        extract_document(read_source(path)),
        [Chunk("Original content.", SourceLocation("line", 1, 1))],
        [[1.0, 0.0]],
        desired(),
    )
    with repository.collection(database_url) as connection:
        old_version = repository.document_version(connection, str(path))
    path.write_text("Delayed content.")
    delayed = extract_document(read_source(path))
    for text in ("Intermediate content.", "Original content."):
        with repository.collection(database_url) as connection:
            current = repository.document_version(connection, str(path))
        path.write_text(text)
        repository.store(
            database_url,
            extract_document(read_source(path)),
            [Chunk(text, SourceLocation("line", 1, 1))],
            [[1.0, 0.0]],
            desired(),
            expected=current,
        )
    with pytest.raises(RagError, match="changed or was deleted"):
        repository.store(
            database_url,
            delayed,
            [Chunk(delayed.sections[0].text, SourceLocation("line", 1, 1))],
            [[0.0, 1.0]],
            desired(),
            expected=old_version,
        )
    with transaction(database_url) as connection:
        assert connection.execute("SELECT content FROM chunks").fetchall() == [
            ("Original content.",)
        ]
