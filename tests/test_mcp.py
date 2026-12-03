import asyncio
import os
import subprocess
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters, types

from rag.storage.database import initialise, transaction


def test_mcp_client_searches_and_pages_through_a_stored_document(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    endpoint, _, state = ollama_server
    state["vectors"] = None
    initialise(database_url)
    source = tmp_path / "birds.txt"
    source.write_text("Birds fly above the water.\n\nBirds rest along the riverbank.\n")
    env = {
        **os.environ,
        "DATABASE_URL": database_url,
        "OLLAMA_BASE_URL": endpoint,
        "EMBEDDING_MODEL": "test:v1",
        "DOCUMENT_PREFIX": "",
        "QUERY_PREFIX": "",
        "CHUNK_SIZE": "8",
        "CHUNK_OVERLAP": "0",
    }
    ingested = subprocess.run(
        [sys.executable, "-m", "rag", "ingest", str(source)],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert ingested.returncode == 0, ingested.stderr
    source.unlink()

    async def check() -> None:
        async with (
            asyncio.timeout(15),
            Client(
                StdioServerParameters(
                    command=sys.executable, args=["-m", "rag", "mcp"], env=env
                )
            ) as client,
        ):
            tools = await client.list_tools()
            assert {tool.name for tool in tools.tools} == {
                "search_documents",
                "get_document",
            }
            result = await client.call_tool(
                "search_documents", {"query": "birds", "top_k": 1}
            )
            assert not result.is_error
            assert result.structured_content is not None
            (hit,) = result.structured_content["results"]
            assert hit["content"] == "Birds fly above the water."
            assert hit["reference"] == {
                "document_id": 1,
                "filename": "birds.txt",
                "chunk_index": 0,
                "location": {"unit": "line", "start": 1, "end": 1},
            }
            assert hit["distance"] == 0
            page = await client.call_tool(
                "get_document", {"document_id": 1, "start_chunk": 0, "limit": 1}
            )
            assert not page.is_error
            assert page.structured_content is not None
            first = page.structured_content
            assert first["filename"] == "birds.txt"
            assert first["chunk_count"] == 2
            assert first["chunks"][0]["reference"] == hit["reference"]
            assert first["next_chunk_index"] == 1
            page = await client.call_tool(
                "get_document",
                {
                    "document_id": 1,
                    "start_chunk": first["next_chunk_index"],
                    "limit": 1,
                },
            )
            assert not page.is_error
            assert page.structured_content is not None
            assert (
                page.structured_content["chunks"][0]["content"]
                == "Birds rest along the riverbank."
            )
            assert page.structured_content["next_chunk_index"] is None
            assert page.structured_content["updated_at"] == first["updated_at"]

    asyncio.run(check())


def test_mcp_bounds_results_and_reports_actionable_tool_errors(
    database_url: str,
    tmp_path: Path,
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    endpoint, requests, _ = ollama_server
    initialise(database_url)
    source = tmp_path / "birds.txt"
    source.write_text("Birds fly.")
    env = {
        **os.environ,
        "DATABASE_URL": database_url,
        "OLLAMA_BASE_URL": endpoint,
        "EMBEDDING_MODEL": "test:v1",
        "DOCUMENT_PREFIX": "",
        "QUERY_PREFIX": "",
        "CHUNK_SIZE": "500",
        "CHUNK_OVERLAP": "75",
    }
    subprocess.run(
        [sys.executable, "-m", "rag", "ingest", str(source)],
        env=env,
        check=True,
        capture_output=True,
        timeout=15,
    )
    with transaction(database_url) as connection:
        connection.execute("""
            INSERT INTO chunks (document_id, chunk_index, content, metadata, embedding)
            SELECT chunks.document_id, n, chunks.content, chunks.metadata, chunks.embedding
            FROM chunks CROSS JOIN generate_series(1, 24) AS n
            """)
        for index, length in enumerate((22_000, 22_000, 33_000)):
            connection.execute(
                "UPDATE chunks SET content=%s WHERE chunk_index=%s",
                ("é" * length, index),
            )

    async def check() -> None:
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "rag", "mcp"], env=env
        )
        async with asyncio.timeout(15), Client(params, mode="legacy") as client:

            async def tool_error(
                name: str, args: dict[str, object], diagnostic: str
            ) -> None:
                result = await client.call_tool(name, args)
                assert result.is_error
                assert diagnostic in "\n".join(
                    block.text
                    for block in result.content
                    if isinstance(block, types.TextContent)
                )

            results = await client.call_tool("search_documents", {"query": "birds"})
            assert results.structured_content is not None
            (hit,) = results.structured_content["results"]
            assert hit["content"] == "é" * 22_000
            page = await client.call_tool(
                "get_document", {"document_id": 1, "limit": 20}
            )
            assert page.structured_content is not None
            assert page.structured_content["next_chunk_index"] == 1
            (chunk,) = page.structured_content["chunks"]
            assert chunk["content"] == hit["content"]
            await tool_error(
                "get_document", {"document_id": 1, "start_chunk": 2}, "64 KiB"
            )
            await tool_error(
                "get_document", {"document_id": 1, "start_chunk": 26}, "past the end"
            )
            await tool_error("get_document", {"document_id": 2}, "Unknown document ID")
            await tool_error("get_document", {"document_id": True}, "document_id")
            await tool_error(
                "search_documents", {"query": "birds", "top_k": 21}, "top_k"
            )
            await tool_error("search_documents", {"query": " "}, "nonempty text")
            end = await client.call_tool(
                "get_document", {"document_id": 1, "start_chunk": 25}
            )
            assert end.structured_content is not None
            assert end.structured_content["chunks"] == []
            assert end.structured_content["next_chunk_index"] is None

            with transaction(database_url) as connection:
                connection.execute(
                    "UPDATE chunks SET content='Birds fly.' WHERE chunk_index < 3"
                )
            default = await client.call_tool("search_documents", {"query": "birds"})
            assert default.structured_content is not None
            assert len(default.structured_content["results"]) == 5
            overridden = await client.call_tool(
                "search_documents", {"query": "birds", "top_k": 20}
            )
            assert overridden.structured_content is not None
            assert len(overridden.structured_content["results"]) == 20

        requests.clear()
        params.env = env | {
            "OLLAMA_BASE_URL": "http://127.0.0.1:1",
            "EMBEDDING_MODEL": "different:v1",
        }
        async with asyncio.timeout(15), Client(params) as client:
            page = await client.call_tool("get_document", {"document_id": 1})
            assert page.structured_content is not None
            assert len(page.structured_content["chunks"]) == 5
            await tool_error("search_documents", {"query": "birds"}, "profile mismatch")
        assert not requests

    asyncio.run(check())
