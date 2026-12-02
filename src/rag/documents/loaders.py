from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from stat import S_ISREG
from typing import Literal
from zipfile import BadZipFile
from zlib import error as ZlibError

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.table import CT_Tc
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError  # type: ignore[import-untyped]
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PyPdfError

from rag.domain import FileIngestError, SourceLocation, UnsupportedSource

FileType = Literal["txt", "md", "pdf", "docx"]
FILE_TYPES: dict[str, FileType] = {
    ".txt": "txt",
    ".md": "md",
    ".pdf": "pdf",
    ".docx": "docx",
}


@dataclass(frozen=True)
class SourceSnapshot:
    path: Path
    file_type: FileType
    data: bytes
    sha256: str


@dataclass(frozen=True)
class SourceSpan:
    start: int
    end: int
    location: SourceLocation


@dataclass(frozen=True)
class Section:
    text: str
    spans: tuple[SourceSpan, ...] = ()


@dataclass(frozen=True)
class ExtractedDocument:
    path: Path
    file_type: FileType
    sha256: str
    sections: tuple[Section, ...]
    extraction: dict[str, str]
    warnings: tuple[str, ...] = ()


def read_source(path: Path) -> SourceSnapshot:
    try:
        resolved = path.resolve(strict=True)
        file_type = FILE_TYPES.get(resolved.suffix.lower())
        if file_type is None:
            raise UnsupportedSource(
                "Supported file extensions are .txt, .md, .pdf and .docx."
            )
        if not S_ISREG(resolved.stat().st_mode):
            raise FileIngestError("Source must be a regular file.")
        data = resolved.read_bytes()
    except (OSError, ValueError) as error:
        raise FileIngestError(f"Cannot read source file: {error}") from error
    return SourceSnapshot(resolved, file_type, data, sha256(data).hexdigest())


def extract_document(source: SourceSnapshot) -> ExtractedDocument:
    if source.file_type == "pdf":
        return _extract_pdf(source)
    if source.file_type == "docx":
        return _extract_docx(source)
    try:
        text = source.data.decode("utf-8")
    except UnicodeError:
        raise FileIngestError("Source file must contain valid UTF-8 text.") from None
    if not text.strip() or "\x00" in text:
        raise FileIngestError("The source file is empty or contains binary text.")
    return ExtractedDocument(
        source.path,
        source.file_type,
        source.sha256,
        (Section(text),),
        {"policy": "utf8-source-v1"},
    )


def _extract_pdf(source: SourceSnapshot) -> ExtractedDocument:
    sections = []
    warnings = []
    try:
        reader = PdfReader(BytesIO(source.data))
        for number, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").replace("\x00", "")
            if text.strip():
                location = SourceLocation("page", number, number)
                sections.append(Section(text, (SourceSpan(0, len(text), location),)))
            else:
                warnings.append(f"Page {number} has no extractable text.")
    except FileNotDecryptedError:
        raise FileIngestError("Cannot extract text from an encrypted PDF.") from None
    except (PyPdfError, ValueError, TypeError, KeyError, IndexError, OSError) as error:
        raise FileIngestError(f"Cannot parse PDF: {error}") from error
    if not sections:
        raise FileIngestError("The PDF contains no usable text.")
    return ExtractedDocument(
        source.path,
        source.file_type,
        source.sha256,
        tuple(sections),
        {"policy": "pdf-page-plain-v1", "parser": "pypdf", "version": version("pypdf")},
        tuple(warnings),
    )


def _table_text(table: Table) -> Iterator[str]:
    seen: set[CT_Tc] = set()
    for row in table.rows:
        for cell in row.cells:
            if cell._tc in seen:
                continue
            seen.add(cell._tc)
            for block in cell.iter_inner_content():
                if isinstance(block, Paragraph):
                    if block.text.strip():
                        yield block.text
                else:
                    yield from _table_text(block)


def _extract_docx(source: SourceSnapshot) -> ExtractedDocument:
    sections: list[Section] = []
    paragraphs: list[str] = []
    spans: list[SourceSpan] = []
    offset = 0
    ordinal = 0

    def flush_paragraphs() -> None:
        nonlocal offset
        if paragraphs:
            sections.append(Section("\n\n".join(paragraphs), tuple(spans)))
            paragraphs.clear()
            spans.clear()
            offset = 0

    try:
        for block in Document(BytesIO(source.data)).iter_inner_content():
            if isinstance(block, Paragraph):
                ordinal += 1
                text = block.text
                if text.strip():
                    spans.append(
                        SourceSpan(
                            offset,
                            offset + len(text),
                            SourceLocation("paragraph", ordinal, ordinal),
                        )
                    )
                    paragraphs.append(text)
                    offset += len(text) + 2
            else:
                flush_paragraphs()
                text = "\n".join(_table_text(block))
                if text:
                    sections.append(Section(text))
        flush_paragraphs()
    except (
        BadZipFile,
        ZlibError,
        PackageNotFoundError,
        XMLSyntaxError,
        KeyError,
        ValueError,
        OSError,
        RecursionError,
    ) as error:
        raise FileIngestError(f"Cannot parse DOCX: {error}") from error
    if not sections:
        raise FileIngestError("The DOCX contains no usable text.")
    return ExtractedDocument(
        source.path,
        source.file_type,
        source.sha256,
        tuple(sections),
        {
            "policy": "docx-main-body-v1",
            "parser": "python-docx",
            "version": version("python-docx"),
        },
    )
