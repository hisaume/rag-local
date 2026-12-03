# (WIP) Local RAG Knowledge Base

A standalone, locally operated document knowledge base for semantic retrieval and question answering using your own documents.

## Features

- Import and maintain documents (PDF, TXT, Markdown, DOCX)
- Semantic search with source references
- Natural-language Q&A grounded in retrieved content
- Read-only MCP server for external AI applications
- Local-first: PostgreSQL/pgvector + Ollama, no cloud services required

## Database setup

The CLI imports and updates individual documents or entire folders, lists and
deletes stored documents, and searches passages with source references.

```bash
uv sync --locked
cp .env.example .env
docker compose up -d --wait
uv run --locked rag init
```

Compose starts PostgreSQL 17 with pgvector, bound to localhost on port 5432.
The local development username, password, and database name are all `rag`.
If port 5432 is occupied, set `RAG_DB_PORT` when starting Compose and set the
matching port in `DATABASE_URL` in `.env`. Environment variables override `.env`.

Initialisation requires a database role that can create schemas and install the
vector extension; the supplied local Docker role has these permissions.
`rag init` creates the tables atomically and can be repeated without deleting
records. It validates existing columns and constraints against the initial
schema and reports unexpected structures instead of repairing them.
Embedding dimensions and the active profile are established by the first
successful ingestion. Repeated initialisation also accepts that ready state.

`docker compose stop` and `docker compose down` preserve the database volume.
`docker compose down --volumes` deletes the local database data.

## Import and search

Start Ollama on the host and install the configured embedding model:

```bash
ollama pull nomic-embed-text:v1.5
uv run --locked rag ingest /path/to/documents
uv run --locked rag search "your question" --top-k 5
```

Import accepts UTF-8 TXT and Markdown, text-extractable PDF, and DOCX main-body
text and tables. A folder import walks subfolders and reports imported, updated,
skipped, and failed counts. Each successful file commits independently. Files
removed from a folder stay in the collection until you run `rag delete`.

Search returns passages with source lines, physical PDF pages, or DOCX body
paragraphs. The filename, document ID, and chunk index identify passages without
a precise location, such as DOCX table text. Lower cosine distances mean closer
matches. The default result count is five.

Re-importing an unchanged file skips extraction and embedding. An update keeps
its document ID. If the update fails, the previous version remains searchable.
PDF pages without extractable text produce warnings. PDFs with no usable text
fail, and extraction order can vary for complex layouts.

The first successful import records the embedding model digest, dimensions,
prefixes, and chunking profile. Incompatible settings fail with a clear message.
The tokenizer is bundled locally and pinned for reproducible chunking; see
`docs/design/L4-IMPLEMENTATION.md`. Embedding requests disable truncation so
text is never silently shortened by Ollama.

The corrected chunker uses `boundaries-v2` to preserve decomposed accents.
Collections created with `boundaries-v1` remain searchable, but ingestion reports
a chunking-profile mismatch. Keep the matching application version for those
collections, or import the source files into a new collection; automatic
re-chunking is not yet implemented.

## Ask a question

```bash
ollama pull qwen3:4b-instruct
uv run --locked rag ask "What do my documents say about this?"
```

`rag ask` searches your collection for each question and uses the selected
passages to generate an answer with source references. When the available
passages cannot support an answer, it reports insufficient evidence. Set
`GENERATION_MODEL` to use a different local chat model that supports structured
output.

## List and delete

```bash
uv run --locked rag list
uv run --locked rag delete 1
```

Listing shows document IDs, filenames, chunk counts, update times, and source
paths. Use the listed ID to delete a document. Both commands use only the
configured database and remain available when Ollama is unavailable or model
settings differ from the collection.

Deletion removes the stored document and its chunks, keeps the original file,
and retains the collection's embedding and chunking profiles. Unknown or invalid
IDs fail clearly. Deletion has no undo operation.

## Diagnose and migrate embeddings

```bash
uv run --locked rag status
uv run --locked rag reindex --embedding-model nomic-embed-text:v1.5
```

Status reports PostgreSQL, Ollama, model availability, and how your settings
compare with the collection's active profiles. Use reindex when you switch
embedding models or change their input prefixes. Replace the example model
with your installed target model. Set the target model's
`DOCUMENT_PREFIX` and `QUERY_PREFIX` in the environment or `.env` before running
reindex. After success, set `EMBEDDING_MODEL` to match the reported profile.

Reindex reads existing chunk text and preserves document and chunk IDs, text,+and source references. Searches continue using the active embeddings while
Ollama generates replacements. RAG writes are paused during reindex, and reads
may wait during the final database copy and swap. If interrupted, use
`rag status` to check the active profile before retrying.

For a local trial, import the ignored `samples/` collection into a disposable
database, record its counts with `rag status`, and check that searches return
the same source references after reindexing with the target model.

## Requirements

- Python 3.14+
- PostgreSQL with pgvector extension
- Ollama with the configured embedding model for imports and search

## Development

Run `./check.sh` for linting, formatting, type checking, and tests.

Database integration tests create a unique disposable database per test. Set
`RAG_TEST_DATABASE_URL` to a local PostgreSQL instance whose role can create
and drop databases and install pgvector. Tests never initialise or clear the
named connection database; it is used only to create disposable databases.

```bash
RAG_TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag ./check.sh
```

To include live model checks, set `RAG_TEST_OLLAMA_URL=http://localhost:11434`.
These checks cover document maintenance, mixed-format retrieval, and grounded
answers through the CLI. Other model adapter and walking-skeleton tests use a
local HTTP test server with controlled responses.

Without those variables, the corresponding integration tests are explicitly
skipped. CI provides PostgreSQL with pgvector and runs the database and HTTP
contract tests. Live model checks are opt-in and require local Ollama.

## Documentation

See `docs/design/` for detailed design and component specifications.
