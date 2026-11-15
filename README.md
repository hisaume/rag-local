# (WIP) Local RAG Knowledge Base

A standalone, locally operated document knowledge base for semantic retrieval and question answering using your own documents.

## Features

- Import and maintain documents (PDF, TXT, Markdown, DOCX)
- Semantic search with source references
- Natural-language Q&A grounded in retrieved content
- Read-only MCP server for external AI applications
- Local-first: PostgreSQL/pgvector + Ollama, no cloud services required

## Database setup

The database foundation and `rag init` are implemented. Ingestion, search, and
other commands remain planned.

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
successful ingestion, which is a later implementation phase.

`docker compose stop` and `docker compose down` preserve the database volume.
`docker compose down --volumes` deletes the local database data.

## Requirements

- Python 3.14+
- PostgreSQL with pgvector extension
- Ollama (with embedding and generation models)

## Development

Run `./check.sh` for linting, formatting, type checking, and tests.

Database integration tests create a unique disposable database per test. Set
`RAG_TEST_DATABASE_URL` to a local PostgreSQL instance whose role can create
and drop databases and install pgvector. Tests never initialise or clear the
named connection database; it is used only to create disposable databases.

```bash
RAG_TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag ./check.sh
```

Without that variable, database integration tests are explicitly skipped. CI
provides PostgreSQL with pgvector and runs them as part of the quality gate.

## Documentation

See `docs/design/` for detailed design and component specifications.
