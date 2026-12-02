from pathlib import Path

import pytest

from rag.documents import loaders
from rag.domain import RagError


def test_load_txt_hashes_bytes_and_keeps_newlines(tmp_path: Path) -> None:
    path = tmp_path / "facts.txt"
    path.write_bytes("Café\r\nSecond line.\r\n".encode())
    document = loaders.extract_document(loaders.read_source(path))
    assert document.path == path.resolve()
    assert document.sections[0].text == "Café\r\nSecond line.\r\n"
    assert len(document.sha256) == 64


@pytest.mark.parametrize(
    "name,content", [("a.csv", b"text"), ("a.txt", b"\xff"), ("a.txt", b"   \n")]
)
def test_reject_invalid_files(tmp_path: Path, name: str, content: bytes) -> None:
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(RagError):
        loaders.extract_document(loaders.read_source(path))


FIXTURES = Path(__file__).parent / "fixtures"


def test_pdf_keeps_physical_pages_and_warns_about_blank_page() -> None:
    document = loaders.extract_document(
        loaders.read_source(FIXTURES / "ordered-pages.pdf")
    )
    from rag.documents.chunking import CHUNKER_ID, chunk_document
    from rag.domain import ChunkingProfile, SourceLocation

    chunks = chunk_document(document, ChunkingProfile(500, 75, CHUNKER_ID))
    assert [chunk.location for chunk in chunks] == [
        SourceLocation("page", 1, 1),
        SourceLocation("page", 3, 3),
    ]
    assert "Café" in chunks[0].content
    assert any("2" in warning for warning in document.warnings)


@pytest.mark.parametrize(
    "filename,message",
    [("image-only.pdf", "no usable text"), ("protected.pdf", "encrypted")],
)
def test_unextractable_pdf(filename: str, message: str) -> None:
    with pytest.raises(RagError, match=message):
        loaders.extract_document(loaders.read_source(FIXTURES / filename))


def test_docx_includes_tables_in_order_without_inventing_locations() -> None:
    from rag.documents.chunking import CHUNKER_ID, chunk_document
    from rag.domain import ChunkingProfile, SourceLocation

    document = loaders.extract_document(
        loaders.read_source(FIXTURES / "body-tables.docx")
    )
    chunks = chunk_document(document, ChunkingProfile(500, 75, CHUNKER_ID))
    assert [chunk.location for chunk in chunks] == [
        SourceLocation("paragraph", 1, 1),
        None,
        SourceLocation("paragraph", 3, 3),
        None,
    ]
    assert "Telescope" in chunks[1].content and "Nested note" in chunks[1].content
    assert chunks[3].content.count("Merged heading") == 1
