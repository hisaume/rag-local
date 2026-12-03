# Local usage and development

Follow the [quick start](../README.md) to set up the database and import your
first document. Run the commands below from the project folder.

## Connect an MCP client

Choose a client that can launch a local stdio MCP server. Set its command to
`uv` with these arguments. Replace the absolute path with the folder that
contains this project's `pyproject.toml` and `.env`.

```text
--directory /absolute/path/to/rag run --locked rag mcp
```

Clients that use an `mcpServers` JSON configuration can use this example.

```json
{
  "mcpServers": {
    "local-rag": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/rag", "run", "--locked", "rag", "mcp"]
    }
  }
}
```

If your client launches with a restricted `PATH`, use the absolute path to
the `uv` executable. Start PostgreSQL and Ollama and import documents before
using search. The MCP tools can search and read passages, and the client can
use them to answer your question. Closing the client can stop its server
process. The collection stays in PostgreSQL.

- `search_documents` returns ranked passages with source references. Set
  `top_k` to request 1–20 results. The default is five.
- `get_document` reads stored passages in document order. Start with the
  `document_id` and `chunk_index` from a hit, then pass `next_chunk_index`
  as `start_chunk` for the next page. It works while Ollama is offline.
- See the [MCP contract](design/L3-COMPONENTS.md#mcp-interface) for page and
  response limits.

## Manage your documents

- `uv run --locked rag list` shows document IDs, filenames, and chunk counts.
- `uv run --locked rag delete 1` removes document ID `1` and its chunks from
  the collection. The original file stays on disk.
- Re-importing an edited file keeps its document ID. If an update fails, the
  previous version stays searchable. Removing a file from a folder leaves its
  imported copy in the collection until you delete it explicitly.
- Import requires UTF-8 for text and Markdown and extractable text for PDFs.
  Complex PDF layouts can affect text order. Word imports include body
  paragraphs and tables. Table text can have a chunk reference without a
  paragraph number.
- Search shows up to five passages by default. Use `--top-k N` to change the
  count. Smaller cosine distances mean closer matches.
- `rag ask` reports when it finds too little evidence. To use a different chat
  model, set `GENERATION_MODEL` to an installed Ollama model that supports
  structured replies.

## Check your setup and switch embedding models

Run `uv run --locked rag status` to see which services are reachable and
whether your model and chunking settings match the collection. Compose runs
PostgreSQL with pgvector on localhost. If port 5432 is in use, set `RAG_DB_PORT`
when starting Compose and use the same port in `DATABASE_URL` in `.env`.
Environment variables override `.env`.

`rag init` can be run again safely. The first import establishes the active
embedding and chunking profiles. Compose stop and down preserve the database
volume. The `--volumes` option to `docker compose down` deletes that data.

To switch embedding models, install the new model in Ollama and set its
`DOCUMENT_PREFIX` and `QUERY_PREFIX` in the environment or `.env`. Then run
`uv run --locked rag reindex --embedding-model MODEL` with the installed model
name in place of `MODEL`. After success, match `EMBEDDING_MODEL` to the
reported profile.

Reindex works from stored chunks and preserves their IDs, text, and source
references. Searches can continue while the new vectors are generated. Writes
pause during reindex, and reads may wait during the final swap. After an
interruption, run `rag status` before retrying.

Changing chunking settings requires re-importing source files into a new
collection. Existing `boundaries-v1` collections stay searchable. For
continued imports into one of those collections, use the matching application
version. See the [chunking contract](design/L4-IMPLEMENTATION.md#reproducible-txt-chunking).

## For downstream engineers

Run `./check.sh` for lint, formatting, type checks, and tests. To include the
database tests, point `RAG_TEST_DATABASE_URL` at a PostgreSQL instance whose
role can create and drop disposable databases and install pgvector.

```bash
RAG_TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag ./check.sh
```

Also set `RAG_TEST_OLLAMA_URL=http://localhost:11434` to run the live model
checks. CI provides PostgreSQL and exercises the MCP server through a real
stdio client with controlled model responses.

See [project design](design/L1-PROJECT.md), [component contracts](design/L3-COMPONENTS.md),
and the [implementation plan](implementation-plan.md).
