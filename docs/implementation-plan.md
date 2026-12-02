# First implementation phases

Status: all three phases are implemented. Phases 1 and 2 were locally verified
on 2026-11-15; phase 3 was locally verified on 2026-12-02. Beads records delivery.

## Target

Import a UTF-8 TXT file, restart the application, and find a relevant passage
with its source reference. This is the first walking skeleton: a small working
path through the CLI, document processing, Ollama, and PostgreSQL.

Follow the contracts in `design/L1-PROJECT.md` through
`design/L4-IMPLEMENTATION.md` and the contractual schema in
`../src/rag/storage/schema.py`. Existing source scaffolds define component
responsibilities.

## Agreed database lifecycle

- `rag init` creates the baseline tables and enables pgvector without requiring
  Ollama. Repeated initialisation is safe.
- Initialisation leaves the embedding dimension unset: there is no embedding
  column or active profile yet.
- The first successful ingestion determines the dimension from actual model
  output. It adds `chunks.embedding VECTOR(n) NOT NULL`, records the active
  profile, and stores the first document and chunks in one transaction.
- Prepare and validate embeddings before opening the transaction that changes
  the schema, so model calls do not prolong database locks.
- Coordinate competing first imports and recheck the active profile inside the
  transaction. Only one import establishes the profile.
- A failed first ingestion leaves the initialised database without a profile,
  embedding column, or partial document.
- Deleting the last document retains the established profile and dimension.
- Changing the active embedding model requires controlled reindexing; an empty
  collection does not silently reset its configuration.

The two database states are **initialised** (baseline tables only) and **ready**
(active profile and dimension-constrained embedding column).

## Phase 1: Prove storage independently

**Input:** the existing schema and placeholder storage modules.

**Changes:**

- Add Docker Compose for PostgreSQL with pgvector.
- Implement database settings, connections, and transaction handling.
- Connect `rag init` through the existing CLI entry point.
- Add integration tests using a disposable real PostgreSQL database.

**Proof:**

- Initialisation creates the expected tables and extension and can be repeated.
- Database constraints reject invalid records.
- Deleting a document removes its chunks.
- Failed transactions leave no partial changes.
- Development data survives a container restart through its persistent volume.
- Storage checks run without Ollama.

**Checkpoint and recovery:** a working database foundation. Tests use disposable
data; reset test storage without touching the development collection.

**Dependencies:** none beyond local Docker and project tooling.

## Phase 2: Build TXT ingestion and search

**Input:** verified phase 1 storage.

**Changes:**

- Load one UTF-8 TXT file and retain line references.
- Implement ordered, overlapping chunks using the configured chunking profile.
- Generate real document and query embeddings through local Ollama.
- Store documents, chunks, vectors, and profiles atomically, including the first
  ingestion transition described above.
- Implement `rag ingest <file>` and `rag search <query>` through shared
  application operations.
- Enforce embedding compatibility before ingestion and search, and chunking
  compatibility before ingestion.

**Proof:**

- Ingest a small fixture with distinct facts, restart the Python process, and
  search with different wording. The expected passage appears with its filename
  and captured line range.
- Search respects the requested result limit, including when fewer chunks exist.
- A failed first ingestion leaves the database initialised and empty.
- Incompatible configuration produces an actionable error rather than mixing
  incompatible data.

**Checkpoint and recovery:** the first working search path. Failed writes roll
back; previously committed data remains usable.

**Dependencies:** phase 1 and a locally available configured embedding model.

**Temporary scope:** TXT files only. Use the intended shared storage and model
interfaces so later formats extend this path.

## Phase 3: Make document maintenance reliable

**Input:** verified phase 2 ingestion and search.

**Changes:**

- Skip unchanged files using source path and SHA-256.
- Replace changed files while preserving document identity.
- Implement `rag list` and `rag delete`.
- Preserve the previous searchable document when replacement fails.

**Proof:**

- Run import, search, unchanged import, update, search, and delete against the
  real database.
- Confirm unchanged imports do not create duplicate records or chunks.
- Force an embedding failure during replacement and confirm the old document
  and chunks remain searchable.
- Confirm deletion removes stored chunks while leaving the source file intact.
- Confirm deleting the last document retains the profile and dimension.

**Checkpoint and recovery:** a small usable knowledge base with safe document
maintenance. Failed replacements preserve the last successful version; deletion
has no recovery feature under the existing design.

**Dependencies:** phase 2.

## Execution and later work

Execute and verify one phase at a time. Run the relevant focused checks and
`./check.sh` at each completion gate, alongside the real-service checks above.
Revisit later phases if observed behaviour invalidates an assumption.

The initial three-phase plan is complete. Phase 3 verification covers the full
import, search, unchanged import, update, search, list, and delete sequence using
real PostgreSQL and local Ollama. Failure checks cover embedding errors, database
rollback during replacement, and conflicting updates or deletion during
preparation. The source file and active profiles survive document deletion.

Track any further implementation through Beads, following
`agents/issue-tracker.md` and the application-delivery skill.

Suggested subsequent order: Markdown and directory ingestion, PDF/DOCX,
read-only MCP, answer generation, then reindexing. These are follow-on directions,
not detailed phase plans.
