from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Annotated

import psycopg
from mcp import types
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from rag.config import Settings, database_url
from rag.domain import DocumentPage, DocumentPassage, RagError, SearchResult
from rag.operations.retrieval import search
from rag.storage import repository

PASSAGE_BYTES = 64 * 1024
ResultCount = Annotated[int, Field(strict=True, ge=1, le=20)]
DocumentId = Annotated[int, Field(strict=True, ge=1, le=2**63 - 1)]
ChunkIndex = Annotated[int, Field(strict=True, ge=0, le=2**31 - 1)]


@dataclass(frozen=True)
class RankedPassages:
    results: list[SearchResult]


def _bounded[T: (SearchResult, DocumentPassage)](passages: list[T]) -> list[T]:
    remaining = PASSAGE_BYTES
    for index, passage in enumerate(passages):
        remaining -= len(passage.content.encode("utf-8"))
        if remaining < 0:
            if index == 0:
                raise ToolError("The first chunk exceeds the 64 KiB response budget.")
            return passages[:index]
    return passages


@contextmanager
def _tool_errors() -> Iterator[None]:
    try:
        yield
    except (RagError, ValueError) as error:
        raise ToolError(str(error)) from None
    except psycopg.Error:
        raise ToolError(
            "Check PostgreSQL availability, DATABASE_URL, and collection permissions."
        ) from None


def serve() -> None:
    server: MCPServer[None] = MCPServer("Local RAG")
    read_only = types.ToolAnnotations(read_only_hint=True)

    @server.tool(annotations=read_only)
    def search_documents(query: str, top_k: ResultCount = 5) -> RankedPassages:
        """Find passages by meaning and return their source references in ranked order."""
        with _tool_errors():
            return RankedPassages(_bounded(search(query, Settings.load(), top_k=top_k)))

    @server.tool(annotations=read_only)
    def get_document(
        document_id: DocumentId, start_chunk: ChunkIndex = 0, limit: ResultCount = 5
    ) -> DocumentPage:
        """Read stored chunks in document order, starting at the given zero-based chunk index."""
        with _tool_errors():
            page = repository.get_document(
                database_url(), document_id, start_chunk, limit
            )
            chunks = _bounded(page.chunks)
            if len(chunks) < len(page.chunks):
                return replace(
                    page,
                    chunks=chunks,
                    next_chunk_index=page.chunks[len(chunks)].reference.chunk_index,
                )
            return page

    server.run(transport="stdio")
