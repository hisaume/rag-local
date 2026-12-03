# Implementation plan

Status: the initial three phases are complete. Phases 1 and 2 were locally
verified on 2026-11-15; phase 3 was locally verified on 2026-12-02. The next four
slices below are planned. Beads records delivery.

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

## Next four slices

The agreed sequence is complete ingestion, grounded answers, operational support,
and read-only MCP. Each slice has a user-visible finish line and independently
verifiable checkpoints. The first slice's source-reference and ingestion
contracts are recorded in `design/L3-COMPONENTS.md` before implementation.

### Implementation branches

| Slice | Local branch |
| ----- | ------------ |
| Complete ingestion | `slice-ingestion` |
| Grounded answers | `slice-answers` |
| Operational support | `slice-operations` |
| Read-only MCP | `slice-mcp` |

Use a separate branch for each slice. The later branches are starting points
from the current `main`; refresh each from the then-current `main` before its
implementation begins so it includes completed predecessor slices. The ingestion
branch carries the preparation documentation and updated delivery workflow.

### Slice 1: Complete ingestion

**Input:** working TXT import, update, search, listing, and deletion, including
profile validation and reproducible chunking.

**Outcome:** import a mixed document folder and search supported documents with
reliable source references.

**Changes and checkpoints:**

1. Generalise source references to line, page, and paragraph ranges, with a
   document/chunk fallback. Preserve stored TXT records and behaviour throughout
   loading, chunking, storage, retrieval, and CLI presentation. Add Markdown.
2. Add text-extractable PDF and DOCX, preserving original order and reliable
   source locations. Image-only PDF extraction reports a clear failure; OCR
   remains outside initial scope.
3. Add recursive folder imports and separate imported, updated, skipped, and
   failed counts. A bad file does not prevent processing other accessible files.

**Proof:** import a fixture folder containing every supported format; restart the
application; retrieve known passages with correct line, page, or paragraph
references. Repeat unchanged imports, update selected files, and include
unsupported, unreadable, corrupt, and image-only files. Verify stable document
identity, no duplicate chunks, correct totals, and preservation of previous
records after failures. Existing TXT lifecycle tests continue to pass.

**Checkpoint and recovery:** each checkpoint leaves TXT import/search usable.
Each successful file commits independently; failed replacements preserve the
last successful version. Existing collections remain readable. Preserve the
pinned tokenizer and established TXT chunking rules; version any new extraction
or boundary rules that can change stored passages.

**Dependencies:** the completed initial phases, local PostgreSQL/Ollama, and
parser selection validated against representative fixtures.

### Slice 2: Add grounded answers

**Input:** mixed-format retrieval with dependable source references from slice 1.

**Changes:** implement `rag ask` through the existing retrieval operations and
configured local generative model. Supply retrieved passages as evidence, return
an answer with references to supplied passages, and report insufficient evidence
without inventing citations. Keep retrieval independent of generation.

**Proof:** use a small collection with questions whose answers are known,
questions needing multiple passages, and questions the collection cannot answer.
Check answer support and citation validity separately from retrieval quality.
Exercise `rag ask` with a controlled Ollama response in CI. Cover empty evidence,
evidence that exceeds the budget, unknown citation IDs, and generation failures.
Verify that generation failures leave the collection usable. Run the known-answer
and insufficient-evidence cases against the local model.

**Checkpoint and recovery:** `rag search` remains usable if generation fails.
Answer generation introduces no persistent conversation history or document
writes. The slice can be disabled without changing stored documents.

**Dependencies:** slice 1 and the configured local generative model. Follow the
[answering contract](design/L3-COMPONENTS.md#answer-generator) and
[generation request limits](design/L4-IMPLEMENTATION.md#grounded-answers).

### Slice 3: Complete operational support

**Input:** working ingestion and answers with recorded active profiles.

**Changes:** implement `rag status`, then `rag reindex` to replace embeddings
safely, including changes in vector dimensions. Status reports service
availability, collection state, active profiles, and compatibility even when
ordinary model-dependent operations cannot run.

**Proof:** migrate using stored chunks without accessing original files. Confirm
that document/chunk identity, text, boundaries, and references remain unchanged.
Force a pre-promotion failure and prove the previous active vectors and profile
remain usable. Verify read availability and write rejection during staging, rollback before
promotion, and actionable recovery information.

**Checkpoint and recovery:** deliver status inspection first. Migration retains
active vectors until the completed replacement and profile are promoted
atomically. Reindexing does not re-chunk text or repair extraction from sources.

**Dependencies:** the established storage/profile contracts. This follows slice 2
in the delivery sequence but does not technically depend on answer generation.

### Slice 4: Add read-only MCP

**Input:** stable retrieval, source-reference, and operational contracts from the
preceding slices.

**Changes:** expose bounded `search_documents` and `get_document` tools over local
stdio using shared application operations. Keep document access read-only and
protocol output separate from human-readable logging.

**Proof:** use a real MCP client to retrieve the same passages and references as
the CLI. Check result bounds, document pagination/ranges, unknown IDs, invalid
inputs, profile mismatch errors, and clean protocol output.

**Checkpoint and recovery:** retain the independent CLI and shared retrieval
path. Starting or stopping the MCP interface does not alter stored documents.

**Dependencies:** stable retrieval and stored-document access. MCP does not
require the application's answer generator: an external client may generate its
own answers. Delivering it last avoids publishing an interface while source
references and operational behaviour are still being settled.

## Slice 1 architecture decisions

The accepted feature recommendations and the following architecture decisions
are established in `design/L3-COMPONENTS.md`. The notes below summarise them.

- Use `SourceLocation(unit, start, end)` and
  `SourceReference(document_id, filename, chunk_index, location)`. Units are line,
  page, or paragraph with one-based inclusive bounds. Absent locations use the
  document/chunk fallback. Store canonical locations in existing JSON metadata
  and decode legacy TXT line metadata at the storage boundary. No table change
  is planned.
- Treat Markdown as original UTF-8 source text with line references. Rendering or
  stripping markup would change the text and source positions; such processing
  needs an explicit later requirement.
- Keep PDF chunks within physical pages. DOCX body paragraph ordinals include
  empty top-level paragraphs; adjacent paragraphs may share a chunk. Extract
  tables, including nested content, in document order without duplicating merged
  cells; table-only chunks use the document/chunk fallback.
- Start with direct pypdf and python-docx adapters. Synthetic probes checked
  pypdf 7.2.0, pdfplumber 0.11.11, and python-docx 1.2.0: simple text, Unicode,
  page boundaries and DOCX block order were usable, but PDF reading order varied
  and nested/merged tables require explicit traversal. These probes do not prove
  extraction quality for arbitrary documents. Pin the selected parser versions
  during implementation and record extraction policy/settings in document
  metadata. Keep the tokenizer pinned independently of the embedding model.
- Traverse folders in deterministic order. Preserve canonical-path identity,
  avoid directory-symlink loops, and process a canonical file once per batch.
- Keep each file atomic. Continue after individual file failures, report them
  separately, and return a nonzero exit status when supported files fail.
  Unsupported files are skipped with a reason. Global configuration or service
  failures should stop the batch with completed totals rather than repeatedly
  attempting every remaining file.
- Import folders as an explicit operation: files absent from a later scan are
  retained in the collection. Removal remains an explicit `rag delete` action.

The first implementation checkpoint should prove existing TXT compatibility,
the shared source-reference contract, and Markdown import/search. PDF/DOCX and
folder processing then build on that verified path within the same slice.
