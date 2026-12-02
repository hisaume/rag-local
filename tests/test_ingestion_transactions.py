from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg
import pytest

from rag.documents.loaders import load_txt
from rag.domain import Chunk, ChunkingProfile, EmbeddingProfile, RagError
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
            load_txt(path),
            [Chunk("Birds fly.", 1, 1)],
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
            load_txt(path),
            [Chunk("Birds fly.", 1, 1)],
            [[1.0, 0.0]],
            desired(),
        )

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
        load_txt(path),
        [Chunk("Birds fly.", 1, 1)],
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
                load_txt(path),
                [Chunk("Birds fly.", 1, 1)],
                [[1.0, 0.0]],
                desired(),
            )
        else:
            with pytest.raises(RagError):
                repository.store(
                    database_url,
                    load_txt(path),
                    [Chunk("Birds fly.", 1, 1)],
                    [[1.0, 0.0, 0.0]],
                    desired(3),
                )
    with repository.collection(database_url) as connection:
        assert repository.profile(connection) == desired()
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (1,)
