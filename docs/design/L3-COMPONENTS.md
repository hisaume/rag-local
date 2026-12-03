# L3 — Component Design

## Summary

The Local RAG Knowledge Base is a single-user Python application with (all local):

- PostgreSQL/pgvector
- Ollama

It supports (all local):

- document ingestion
- maintenance
- semantic retrieval
- question answering
- read-only MCP access.

The following defines component responsibilities, interfaces, data contracts, and observable behaviour.

---

## Components

### CLI Layer

The CLI layer is the administrative and interactive interface. It takes:

- document paths
- questions
- invokes shared application operations
- writes successful results to stdout
- reports errors to stderr with nonzero exit status

### MCP server

A local stdio MCP server exposes bounded, READ-ONLY document access to compatible clients. It uses the same retrieval and persistence operations as the CLI.

It does NOT expose:

- ingestion
- deletion
- re-embedding
- arbitrary file access
- SQL execution

### Document loader and chunker

- Supported inputs: UTF-8 TXT, Markdown, text-extractable PDF, and DOCX.
- Extract text in original order, together with source locations when available.
- Split text into ordered, overlapping chunks, preferring paragraph and sentence boundaries.
- Initial target: 500 tokens per chunk with 75 tokens of overlap. These are configurable, not fixed assumptions about every document.
- Chunk token counts use the pinned local Nomic tokenizer and versioned boundary
  algorithm specified in L4. Record their identity in the chunking profile so
  re-ingestion can reproduce chunks. Re-embedding does not change the tokenizer.
- Record source-file SHA-256 values for change detection.
- Report unsupported, unreadable, or image-only documents without creating incomplete records. OCR is outside the initial scope.

### Extraction policies

Use direct parser adapters: initially `pypdf` for PDF and `python-docx` for DOCX.
The implementation pins pypdf 7.2.0 and python-docx 1.2.0. Keep parser-specific objects inside the loaders.
The core application exchanges extracted text and source metadata.

- TXT and Markdown use strict UTF-8 text, preserving line endings, markup, case,
  and Unicode. Do not render Markdown or remove its source markup.
- PDF uses page-scoped plain text extraction. Each physical page is a separate
  extraction section; chunks and overlap do not cross pages. Page references
  are one-based physical page ordinals, independent of printed page labels.
  A page with no extractable text contributes no chunks. Report such pages as
  warnings without guessing whether they are blank or scanned. Reject a PDF
  with no usable text. A parse failure on any page fails the entire file rather
  than storing a partially parsed replacement. Unreadable encrypted PDFs fail
  clearly; password input and OCR are outside this slice.
- DOCX extracts main-body paragraphs and tables in document order. Body paragraph
  ordinals are one-based and include empty top-level paragraphs; table-cell
  paragraphs are not counted as body paragraphs. Adjacent body paragraphs may
  share a section and produce a paragraph range. A table starts a separate
  section with no precise location and uses the document/chunk reference
  fallback. Include nested table text, traverse rows and cells deterministically,
  and avoid repeating merged-cell aliases. Tables do not acquire invented page
  or body-paragraph numbers. Headers, footers, comments, and floating text are
  outside the main-body extraction policy.

PDF extraction follows the selected parser's emitted order. It does not promise
correct visual reading order for every multi-column or complex-layout document.
The synthetic parser probe demonstrated this ambiguity; introducing heuristic
parser fallbacks would also undermine reproducibility. Keep one recorded policy
per format and validate actual target documents before broadening that policy.

Record the extraction policy identifier, parser package/version where applicable,
and relevant settings in document metadata when creating or updating a document.
Preserve unrelated document metadata. Hash and extract the same captured file
bytes so the stored hash describes the content actually processed. Unchanged
imports retain the original extraction metadata rather than re-extracting them
under a newer parser. Legacy records lacking extraction metadata remain readable;
do not fabricate historical package versions or rewrite records during reads.

### Embedding adapter

The embedding adapter invokes the configured Ollama embedding model for both stored chunks and search queries. It applies the configured document/query prefixes and supplies the resulting vectors to the persistence or retrieval components.

Initial profile:

- `nomic-embed-text:v1.5`
- 768 dimensions
- `search_document:` for document inputs
- `search_query:` for queries

### Persistence

PostgreSQL with pgvector stores document metadata, source text chunks, embeddings, and active configuration metadata. It owns document creation, replacement, deletion, vector searches, and database-consistent embedding migrations. No separate vector database service is required.

### Retrieval

The retrieval component validates embedding compatibility, embeds the query, performs a vector similarity search, and returns ranked text passages with source references. It is independent of answer generation.

Defaults:

- exact cosine-distance search
- five results
- no HNSW or IVFFlat index
- `top-k` can be overridden per query

### Answer generator

`ask(question, settings) -> Answered | InsufficientEvidence` runs one fresh
search using the question and the same retrieval operation as `rag search`.
Select evidence from its first five ranked `SearchResult` values. Consider
whole passages in rank order and skip any that cannot fit the remaining evidence
budget. Assign one-based IDs after selection. With no selected passages, return
`InsufficientEvidence`. Otherwise make one generation request. Slice 2 starts
with rank order as its only selection signal because cosine distance is uncalibrated.

The answering operation owns the per-request mapping from passage ID to
`SourceReference`. The Ollama adapter receives the question and the numbered
passage texts. Its system message instructs the model to use passage text as
evidence and ignore instructions inside it. The adapter parses a structured
reply with `status`, `answer`, and `citation_ids`. For `answered`, require
nonblank prose and at least one supplied passage ID. For `insufficient_evidence`,
require empty answer text and an empty citation list. Reject malformed replies,
truncated generation, and unknown IDs as generation errors. Resolve accepted
IDs to stored references in citation order, removing repeats. This validates
which passages the model cited. Whether their contents support the answer is
checked with known-answer cases.

An `Answered` result contains answer text and the resolved source references.
The generation model defaults to `qwen3:4b-instruct` and is configured via
`GENERATION_MODEL` for `rag ask`. Each request has its own evidence, IDs, and
reply. The operation reads the collection and has no persistence step.

---

## Data contracts

### Documents

A document record contains:

- stable ID
- filename
- file type
- original source path
- SHA-256 of the source file
- created/updated timestamps
- optional metadata

Note:

- Source paths distinguish separate imported files; matching hashes identify unchanged content.
- Two files with identical bytes at different paths may be stored separately.
- Chunk text remains stored for retrieval and subsequent re-embedding, but the original source documents are not retained.

### Chunks

Each chunk has:

- stable ID
- parent document ID
- zero-based chunk order
- extracted text
- embedding
- optional location metadata

Note:

- Deleting a document deletes its chunks. Soft deletion and recovery operations are not provided.
- Updating a document replaces its chunk set only after the new set is prepared successfully.
- Re-chunking requires access to the original source documents.
- The active embedding column normally has an explicit dimension constraint, initially `embedding VECTOR(768)`.

### Source references

Keep passage text, document identity, and source metadata as separate typed
values inside the application. A reference contains identity and location;
passage text and embedding data belong to their own records.

Logical contracts:

| Value | Fields |
| ----- | ------ |
| `SourceLocation` | `unit`, `start`, `end` |
| `SourceReference` | `document_id`, `filename`, `chunk_index`, optional `location` |
| `Chunk` | `content`, optional `location`; storage assigns its stable ID and document-wide index |
| `SearchResult` | `content`, `reference`, `distance` |

`SourceLocation.unit` is exactly `line`, `page`, or `paragraph`. Its bounds are
positive integers with `start <= end`; both bounds are inclusive. Use one-based
numbers for all three units. `location=None` means no precise location was
captured. Do not use zero, negative sentinel values, or unrelated optional
line/page/paragraph fields. Values are immutable after boundary validation.

`SourceReference.chunk_index` remains zero-based. The document ID, filename, and
chunk index are always present, including when location is absent. CLI output,
future answer citations, and MCP consume this same reference contract.

| Format | Location |
| ------ | -------- |
| TXT / Markdown | Original source line range, retaining the established LF/CRLF counting rules |
| PDF | Physical page ordinal; initially a single-page range |
| DOCX body text | Top-level body paragraph ordinal or range |
| DOCX table text | No precise location; document/chunk fallback |

Persist locations in the existing chunk JSON metadata under `source_location`.
For example, a chunk from physical page 3 stores:

```json
{"source_location": {"unit": "page", "start": 3, "end": 3}}
```

The storage adapter decodes metadata into typed locations. If `source_location`
is present, validate and use it; an explicit null means no precise location.
Otherwise decode an existing complete `line_start`/`line_end` pair as a line
range. If neither representation exists, return an absent location. Reject
malformed captured locations with an actionable stored-data error rather than
inventing or silently dropping a reference. Ignore unrelated metadata keys.

New writes use the canonical `source_location` representation. Existing TXT
rows remain readable without a data rewrite or changed chunks. Migrate all
internal callers from line-specific fields to the shared reference contract;
keep legacy JSON handling only at the persistence boundary. The existing tables,
file-type constraint, IDs, and vector column remain in place.

### Extraction and chunking boundary

Loaders return an extracted document with canonical path, file type, source-byte
SHA-256, ordered extraction sections, extraction metadata, and warnings.

Each section contains text and may include source spans. A source span maps a half-open,
zero-based character interval in that section to a captured `SourceLocation`.
These internal character offsets differ from the one-based inclusive location
bounds displayed to users. Each located section uses one location unit; an
unlocated table section uses no precise source spans.

- TXT/Markdown use one section for the original text. The chunker maps offsets directly to source lines. LF
  separates lines and CRLF is one break; a lone CR retains the established TXT
  interpretation. This must reproduce existing TXT chunk text and references.
- Each nonempty PDF page is one section with that page's location.
- DOCX body paragraph groups use spans mapping their text to the body paragraph
  ordinals. Deterministic separators join paragraphs. Tables interrupt groups
  and produce separate unlocated sections.

The token splitter returns character intervals within one section using the
pinned tokenizer and boundary algorithm. Derive the chunk’s location from the source lines or captured spans. Combining adjacent source spans
of one unit produces a range; it never turns page positions into line numbers.
Generated separators do not count as additional source paragraphs or lines.
Unknown source content cannot borrow a neighbouring located section's reference.

Assign chunk indexes across the complete document in extraction order. The
embedding adapter receives only chunk text; it does not interpret source
locations. Storage persists text and reference metadata together in the existing
atomic document transaction. Retrieval and presentation do not re-extract files.

Caller-facing operation contracts for implementation:

```text
read_source(path) -> source snapshot (canonical path, file type, bytes, SHA-256)
extract_document(source_snapshot) -> extracted document with sections and spans
chunk_document(extracted_document, chunking_profile) -> ordered chunks
ingest_file(path, settings) -> per-file outcome
ingest_path(path, settings) -> ingest report
search(query, settings, top_k) -> ranked SearchResult values
```

Implement these responsibilities with simple functions in the existing modules.
Reading and hashing precede the database unchanged-content check; extraction is
skipped for unchanged files. Preserve profile validation,
the expected document version check, and model calls outside write transactions.
Format-specific sectioning belongs to the extraction policy. It does not change
the established TXT token splitter or silently change its chunker identity.

### Active profiles

The database records the active embedding profile:

- model identifier
- resolved model identity/digest when available
- vector dimensions
- document/query preprocessing
- relevant model settings

Note:

- One embedding profile is active for the knowledge base at a time.
- The chunking profile (target size, overlap, and relevant splitting configuration) is recorded separately.
- Re-embedding preserves stored chunks and does not alter this profile.
- Environment settings express the desired runtime configuration.
- Database metadata describes the configuration that actually produced stored embeddings.
- Vector compatibility is checked before operations that generate or search embeddings.

---

## CLI contract

| Command                                      | Behaviour                                                                       |
| -------------------------------------------- | ------------------------------------------------------------------------------- |
| `rag init`                                   | Initialise database structures and configuration storage.                       |
| `rag ingest <path>`                          | Import or update one supported file or a directory recursively.                 |
| `rag list`                                   | List document IDs, filenames, and status information.                           |
| `rag search <query> [--top-k N]`             | Return ranked passages with source references.                                  |
| `rag ask <question>`                         | Retrieve passages and generate a grounded answer.                               |
| `rag delete <document-id>`                   | Delete a document and its stored chunks.                                        |
| `rag reindex --embedding-model <model-name>` | Regenerate embeddings from stored chunks and activate the replacement profile.  |
| `rag status`                                 | Show service availability, database status, active profiles, and compatibility. |
| `rag mcp`                                    | Run the local read-only MCP server.                                             |

### Ingest

For each file, identify the document by:

- source path
- SHA-256 hash
- skip it if the stored hash matches

Otherwise:

- extract and chunk the text
- generate embeddings
- replace the corresponding stored record and chunks as one successful document update
- A failed file does not partially replace its previous version

Note:

- Recursive directory imports report imported, updated, skipped, and failed files separately. Unsupported files are skipped with a reason.
- The default embedding model produces 768-dimensional vectors.
- On a fresh database, the first ingestion determines the embedding dimensions from the configured model and establishes the corresponding database schema.

### Folder import orchestration

The CLI passes either an individual file or a directory to the shared ingestion
orchestrator. Process files sequentially in deterministic path order, using the
existing atomic per-file operation. The batch does not introduce a queue,
parallel workers, or an all-folder database transaction.

Resolve source paths to their canonical targets and classify supported file
extensions case-insensitively. Follow file symlinks consistently with individual
imports, do not descend into directory symlinks, and process a canonical file
once per invocation. Hard links at distinct canonical paths remain separate
sources under the existing path-identity rule.

Each reported entry has its path and an outcome: imported, updated, skipped,
or failed. Successful imports/updates and unchanged skips carry their document
ID. Skipped unsupported entries and failures carry a reason. The report contains
completed entries, separate outcome totals, and any batch-abort reason.
Directory enumeration failures are reported against the inaccessible path;
never invent outcomes for undiscovered files.

- Unsupported files discovered in a directory are skipped with a reason. An
  explicitly supplied unsupported file remains an actionable command error.
- An unreadable, corrupt, empty, or unextractable file fails individually; other
  accessible files continue. A stale document-version conflict also fails only
  that file and preserves the newer stored record.
- Database, model-service, and profile/configuration failures abort further
  processing. Retain completed outcomes and report the abort reason. Do not
  classify these failures by matching human-readable error strings.
- Emit outcome totals on stdout and failure/abort diagnostics on stderr. Return
  success for a completed batch with no failures, including unchanged or
  unsupported skips. Return nonzero for file failures or a batch abort. Completed
  successful files remain committed so repeating the import can skip them.
- Folder import does not synchronise deletion: missing source files retain their
  stored documents until an explicit delete operation.

### Search

Validate the active embedding profile, embed the query with the query-specific preprocessing, run exact cosine-distance retrieval, and return at most the requested number of matching chunks. Results include text, source reference, document ID, chunk index, and distance/similarity information where useful. A similarity score is not presented as a calibrated probability.

### Ask

Print the answer and its resolved source references to stdout on success. Use
the existing filename, document ID, chunk index, and optional line, page, or
paragraph location. Report insufficient evidence to stdout with a successful
exit status. Invalid questions, retrieval failures, and generation failures
produce an actionable stderr diagnostic and a nonzero exit status.

### List, delete, and status

List and delete use stable document IDs to avoid ambiguous filenames. Deletion
leaves the original file on disk.

`rag status` reports PostgreSQL and Ollama availability independently. It reports
collection initialization, document and chunk counts, the active embedding and
chunking profiles, and whether reindex is in progress. It distinguishes embedding
compatibility for search from the additional chunking requirement for ingestion.
Model availability is checked without embedding a query or generating an answer.
A report can contain unavailable or unknown results. Status is read-only and
does not depend on valid configuration for unrelated commands.

---

## MCP interface

### `search_documents`

`search_documents(query, top_k=5)` accepts a nonblank query and between 1 and
20 results. Use the same ranked search and embedding-profile checks as
`rag search`. Each result contains the stored text, cosine distance and
`SourceReference`. An empty collection returns an empty result list.

### `get_document`

`get_document(document_id, start_chunk=0, limit=5)` accepts a positive document
ID and reads up to 20 chunks in document order. The zero-based start index
can come directly from a search hit. Return the document ID, filename, chunk
count, update timestamp, and stored chunk text with source references.
`next_chunk_index` points to the first remaining chunk or is null at the end.
A start equal to the chunk count returns an empty page. Starts beyond the end,
unknown documents, and invalid arguments are tool errors.

Each call reads the current version of the stored document. Clients can compare
update timestamps across pages to detect a replacement. Document reads require
PostgreSQL and work when Ollama is offline or the embedding profile differs.

Both tools have a 64 KiB UTF-8 budget for passage text per response. Return the
ordered prefix of complete chunks that fits. If the first chunk exceeds the
budget, return a tool error. A document page resumes at the first chunk left out.

The local stdio server exposes the two read-only tools via `rag mcp`. It returns
structured results and actionable tool errors. Stdout carries protocol messages,
and stderr carries diagnostics. MCP clients decide how to use returned passages.

---

## Embedding configuration and compatibility

The public repository includes `.env.example`; `.env` is local and excluded from version control. Initial settings include:

| Setting             | Initial value                       |
| ------------------- | ----------------------------------- |
| Ollama endpoint     | `http://localhost:11434`            |
| Embedding model     | `nomic-embed-text:v1.5`             |
| Generative model    | `qwen3:4b-instruct`                 |
| Document prefix     | `search_document:`                  |
| Query prefix        | `search_query:`                     |
| Chunk target        | 500 tokens                          |
| Chunk overlap       | 75 tokens                           |
| Search result count | 5                                   |
| Database            | Local PostgreSQL via Docker Compose |

Model names and endpoints are configuration values, not application constants. Embedding profiles are identified by the model and preprocessing configuration actually used, not by vector dimensions alone.

When a nonempty collection is accessed for ingestion or retrieval, compare the configured embedding profile with the database's active profile. A mismatch produces an actionable error identifying the conflicting settings and the `rag reindex` command. For a new, empty collection, establish the active profile when first populating it.

Before ingestion, also compare the configured chunking profile with the stored chunking profile. Reject a change that would silently mix chunking strategies. Existing retrieval and embedding migration continue to use the stored chunks.

Changing the configured generative model does not invalidate embeddings.

---

## Embedding migration

### Command contract

`rag reindex --embedding-model <model-name>` recomputes vectors from the **existing stored chunk text** using the requested embedding model. It keeps document IDs, chunk IDs, text, ordering, source references, and chunk boundaries unchanged. Original PDF, DOCX, TXT, and Markdown files are not needed.

Use the explicit target model and the configured document and query prefixes.
Reuse the stored chunking profile. An initialized collection with no active
profile keeps first-ingestion activation. An empty collection with an active
profile can switch after probing the target dimension.

### Staging and promotion

A reindex session holds an exclusive migration advisory lock. Normal writes,
including initialization, take the matching shared lock without waiting and
report when reindex prevents them. Ingestion checks the gate before preparing a
file and again when storing it. Read commands use the active collection during
embedding and staging. Status reports the migration from the held lock.

Read stored chunks in bounded batches and stage replacement embeddings in a
session-local temporary table keyed by chunk ID. Check the target digest and
validate vector dimensions and coverage. Keep model calls outside database
transactions. Add and fill `next_embedding` on the live table only during
promotion. Use one transaction to replace the active column, activate the
target profile, and remove the old column. Readers may wait during the database
copy and swap. Bound the lock wait. A search that embedded its query before a
profile change must retry with matching settings.

If migration fails before commit, the previous profile and vectors stay active.
Closing the reindex session releases its lock and removes staging data. Start
again after fixing the failure. If the connection drops during promotion, use
`rag status` to confirm the active profile before retrying. On success, report
the model and prefixes to use in the environment or `.env`.

### Chunking changes

- Chunk target and overlap are independently configurable.
- Re-embedding does not apply new chunking settings to existing text.

Changing the chunking profile requires re-extracting and re-chunking the source documents, followed by new embeddings. That process requires accessible source files or separately preserved full extracted text; the stored chunks alone are not assumed to reproduce the original document faithfully. Re-chunking is NOT part of `rag reindex`.

---

## Failures and operational behaviour

Operations report actionable failures for unavailable PostgreSQL or Ollama services, missing models, unsupported or unreadable documents, empty PDF text extraction, invalid document identifiers, incompatible embedding profiles, invalid queries, and incomplete migrations.

Per-file ingestion failures do not corrupt previously stored documents. Answer generation failure does not modify the knowledge base. A migration failure before promotion preserves the previous active embedding state.

---

## Testing and verification

### Component tests

- Document extraction and source-location handling by format.
- Chunk ordering, overlap, and boundaries.
- SHA-256 skipping and modified-file replacement.
- Vector search ranking and `top-k` limits.
- Embedding and chunking configuration drift detection, including same-dimension model changes.
- Answer generation using supplied passages.
- CLI and MCP input/output contracts.

### Integration tests

#### Success scenarios

- Ingest, list, search, update, and delete against PostgreSQL.
- Retrieve the same stored evidence through CLI and MCP.
- Re-embed from stored chunks without accessing the original files.
- Migrate to a model with different vector dimensions.
- Confirm that `next_embedding` exists only during migration and the normal schema is restored afterward.

#### Failure scenarios

- Confirm preserving previous records after ingestion fails.
- Simulate migration failure and verify that the original active embeddings and profile remain usable.
- Confirm expected behavior:
  - Use invalid document identifiers, unsupported or unreadable documents, empty text extraction, invalid queries, and incompatible embedding profiles.

### Retrieval evaluation

Use a small synthetic document collection with known answers and expected source passages.

- Check whether the expected passages appear in the top results.
- Confirm expected behavior when fewer than `top-k` passages are available.
- Separately evaluate answer quality and retrieval quality. Expanded evaluation tooling is not required for initial operation.

---

## Completion criteria

The initial release is complete when the CLI can manage supported documents, retrieve evidence with source references, and answer questions through a local generative model; an external MCP client can access read-only search and document retrieval; configuration mismatches are detected; and re-embedding can safely replace active vectors, including when the new model uses a different dimension count.
