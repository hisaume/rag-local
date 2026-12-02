from pathlib import Path

import pytest

from rag.documents import loaders
from rag.domain import RagError


def test_load_txt_hashes_bytes_and_keeps_newlines(tmp_path: Path) -> None:
    path = tmp_path / "facts.txt"
    path.write_bytes("Café\r\nSecond line.\r\n".encode())
    document = loaders.load_txt(path)
    assert document.path == path.resolve()
    assert document.text == "Café\r\nSecond line.\r\n"
    assert len(document.sha256) == 64


@pytest.mark.parametrize(
    "name,content", [("a.md", b"text"), ("a.txt", b"\xff"), ("a.txt", b"   \n")]
)
def test_reject_invalid_files(tmp_path: Path, name: str, content: bytes) -> None:
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(RagError):
        loaders.load_txt(path)
