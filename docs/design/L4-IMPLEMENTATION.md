# L4 — Implementation

Use the `scaffolding-as-context` skill to consume the source scaffolds. Preserve the contractual schema in `src/rag/storage/schema.py`.

- CLI and MCP are adapters over shared operations.
- SQL belongs in `storage/`.
- Ollama calls in `models/`.
- extraction/chunking in `documents/`.
- Keep the existing `rag.__main__:main` entry point and connect it to the CLI during implementation.

- Use the CLI/MCP behaviour and test requirements in L3. Do not introduce new persistence systems, frameworks, or public commands without approval. - Flag conflicts rather than silently changing contractual anchors.

## VECTOR(n)

- `rag init` creates the baseline tables but does not select an embedding dimension.
- The first successful ingestion adds `chunks.embedding VECTOR(n) NOT NULL` and establishes the active profile in the same transaction.
- Stage re-embeddings in a session-local temporary table with a primary key on
  chunk ID. In the promotion transaction, copy the validated values to
  `next_embedding VECTOR(n)`, enforce completeness, and swap the column and
  embedding profile. Keep the migration gate separate from the collection lock
  used to coordinate short database operations. Acquire the migration gate
  first when both locks are needed.

## Reproducible TXT chunking

The chunking tokenizer is a permanent part of the chunking profile. It remains
independent of the currently configured embedding model. Re-embedding uses
stored chunk text and does not change this tokenizer or the chunk boundaries.

### Pinned tokenizer

- Runtime: Hugging Face `tokenizers==0.22.2`.
- Repository: `nomic-ai/nomic-embed-text-v1.5`.
- Revision: `e9b6763023c676ca8431644204f50c2b100d9aab`.
- File: `tokenizer.json`, bundled unmodified as
  `src/rag/documents/assets/nomic-tokenizer.json`.
- SHA-256: `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66`.
- Source: <https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/tree/e9b6763023c676ca8431644204f50c2b100d9aab>.
- Licence: Apache 2.0; the bundled assets include the licence and attribution.

Load the local file, verify its checksum, and disable padding and truncation.
Tokenise with `add_special_tokens=False`. Chunk sizes measure document-content
tokens; document prefixes and model special tokens are not included. No model
weights or network downloads are required for chunking.

### Boundary algorithm: `boundaries-v2`

1. Hash the original file bytes with SHA-256. Decode as strict UTF-8, preserving
   original text and line endings. Reject empty, whitespace-only, binary/NUL,
   unreadable, or invalid UTF-8 files.
2. Tokenise the whole text once. Use character offsets into the original text,
   preserving its case, accents, and punctuation rather than decoding token IDs.
3. Starting at the current token, consider at most the configured chunk size
   (default 500). If this reaches the final token, retain the remainder.
4. Otherwise, consider boundaries from `start + max(overlap + 1, size // 2)`
   through the token limit, inclusive. Prefer the last paragraph boundary in
   that range, otherwise the last sentence boundary, otherwise the token limit.
   A paragraph boundary has a gap matching `\r?\n[ \t]*\r?\n`. A sentence
   boundary has a nonempty gap and a preceding token ending in `.`, `!`, or `?`.
5. If the chosen end would split a WordPiece word, move it back to that word's
   first token when doing so leaves a nonempty chunk. Words longer than the
   token budget may be split.
6. Extend the final character offset over immediately following Unicode
   nonspacing marks (category `Mn`). Store the original substring from the first
   token's start through that extended end, preserving decomposed accents. The
   next start is `max(start + 1, end - overlap)` (default overlap 75).
   Move that start back over `##` continuation tokens to a word start. If this
   would prevent forward progress, start at the previous end instead. Overlap
   is therefore a target and can vary to preserve words and forward progress.
7. Assign zero-based chunk indexes and one-based start/end line numbers from
   the original character positions. Count LF characters; CRLF represents one
   line break. A lone CR is whitespace, not a line break in this algorithm.

For identical bytes and the same recorded profile, re-ingestion must reproduce
chunk content, order, and source line ranges. Tokenizer upgrades or boundary
changes require a new `chunker_id`; they must not silently change an existing
collection's ingestion behaviour.

`boundaries-v2` corrects `boundaries-v1`, which could omit trailing decomposed
accent marks. The tokenizer revision and checksum remain unchanged. Existing
profiles keep their original identity and remain searchable. Ingestion rejects
an older chunker profile instead of silently mixing algorithms; use the matching
application version or import source files into a new collection until an
explicit re-chunking operation is available.

The stored `chunker_id` combines the repository/revision, tokenizer checksum,
runtime version, and boundary algorithm version. Chunk size and overlap remain
separate profile fields. Changing any of these requires an explicit re-chunking
operation using source files; `rag reindex` only regenerates embeddings.

## Ingestion and retrieval

- `rag ingest <path>` imports or updates a supported file or walks a folder.
  Source paths are resolved to absolute paths, including symlinks. Matching
  source-path/hash pairs are skipped; matching hashes at different paths are
  separate documents.
- Both embedding prefixes are configurable. The adapter adds one space after a
  nonempty prefix and sets Ollama `truncate=false`. Oversized input fails visibly.
- Resolve the local model digest before embedding and check it again afterward.
  Reject malformed, zero, non-finite, inconsistent-dimension, or missing vectors.
- Before generating vectors, validate stored model identity and preprocessing;
  ingestion also validates the chunking profile. Recheck profiles under the
  shared database transaction lock before storing or searching.
- First ingestion is identified by the absence of the singleton active profile,
  embedding column, documents, and chunks. Disagreement is an error, not a reason
  to reset the collection. No separate first-ingestion flag is stored.
- First-ingestion schema changes, profile activation, and document/chunk inserts
  commit atomically. Model calls occur outside that database transaction.
- `rag init` accepts both the baseline schema and a ready schema whose vector
  dimension matches the stored profile. Deleting all documents retains the profile.
- Search returns exact cosine-distance ranking with deterministic document/chunk
  tie-breaking and at most `top-k` results. Empty initialised collections return
  no results without calling Ollama, including after deletion of the last
  document while retaining its profile. Scores are distances, not probabilities.

See L3 for extraction, source-reference, and folder import contracts.

## Grounded answers

- Use `operations/answering.py` for evidence selection and reference resolution.
  Use `models/generation.py` for the prompt, Ollama request, and wire-format
  validation. The CLI formats the result after validation succeeds.
- Send one non-streaming request to Ollama's `/api/chat` with a JSON schema in
  `format`. Put the question and numbered passage texts in the user message as
  JSON and keep instructions in the system message. Request plain answer prose
  and return citation IDs in the dedicated reply field.
- Start with an 8,192-token context and a 768-token generation limit. Budget
  6,000 UTF-8 bytes for the serialized evidence array and 1,000 UTF-8 bytes for
  the serialized question string, including JSON escaping. Reject oversized
  questions before retrieval. These byte limits leave headroom for message
  framing and generation and are independent of the embedding tokenizer.
- Validate completion and reply fields before emitting any answer. Reject
  incomplete or malformed replies and propagate transport failures as command
  errors. Keep `rag search` independent of generation settings.

See [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs).

## MCP adapter

- Run the MCP Python SDK server over stdio from `rag mcp`. Validate argument
  types and bounds at the tool boundary and use the SDK's structured results.
- Reuse retrieval for search. Read document metadata and the requested chunk
  page together under the existing collection lock. Decode chunk locations with
  the same logic as search.
- Apply the UTF-8 passage budget to the ranked or paginated result before
  returning it. Use the next omitted chunk as the continuation when a page is
  shortened by the budget.

## Document maintenance

- Ingestion returns an explicit `imported`, `updated`, or `skipped` result and the
  stable document ID. The CLI reports the corresponding outcome on stdout.
- Compare configured model identifiers, prefixes, and chunking settings with the
  stored profile before deciding whether an import is unchanged. An unchanged
  import preserves records, chunk IDs, metadata, and timestamps and makes no
  Ollama requests. It does not need to resolve a digest because no vectors are
  generated or searched.
- For a changed file, prepare all replacement chunks and embeddings before the
  write transaction. Preserve the document ID, creation time, and document
  metadata. Update its hash and update time, delete its old chunks, and insert
  the new ordered chunk set in one transaction. Chunk IDs may change.
- Capture the existing document ID, hash, and update timestamp before preparing
  embeddings. Under the collection transaction lock, verify that this version is
  still current
  before writing. A concurrent update or deletion causes an actionable retry
  error, including when intervening updates restore the original content hash.
  If another import already stored the same target hash with the same
  profiles, report `skipped` instead. A delayed update must not recreate a
  document deleted during preparation.
- Extraction, model, and database failures preserve the last committed document,
  its metadata, and its complete chunk set.
- `rag list` returns documents ordered by ID, displaying their filenames,
  canonical source paths, chunk counts, and update times. It reads stored
  information without requiring the original files or loading model settings.
- `rag delete <document-id>` accepts a positive signed 64-bit integer, removes
  the document and its chunks atomically, and reports unknown IDs as errors.
  It never deletes the original source file or the active profiles/vector column.
  Repeating deletion reports an unknown ID. There is no undo operation.
- Listing and deletion require only database configuration and use the same
  collection lock as ingestion. They remain available when Ollama is unavailable
  or the desired embedding/chunking settings differ from stored profiles.
