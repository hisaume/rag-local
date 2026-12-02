from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from rag.domain import RagError


@dataclass(frozen=True)
class TextDocument:
    path: Path
    text: str
    sha256: str


def load_txt(path: Path) -> TextDocument:
    if path.suffix.lower() != ".txt":
        raise RagError("This phase supports individual UTF-8 .txt files only.")
    try:
        resolved = path.resolve(strict=True)
        data = resolved.read_bytes()
        text = data.decode("utf-8")
    except OSError, UnicodeError, ValueError:
        raise RagError(
            "Cannot read the source file; provide a readable UTF-8 TXT file."
        ) from None
    if not text.strip() or "\x00" in text:
        raise RagError("The source file is empty or contains binary text.")
    return TextDocument(resolved, text, sha256(data).hexdigest())
