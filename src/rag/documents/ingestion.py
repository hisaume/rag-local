from pathlib import Path

from rag.config import Settings
from rag.documents.chunking import chunk_text
from rag.documents.loaders import load_txt
from rag.domain import EmbeddingProfile, IngestResult, RagError
from rag.operations.profiles import check_digest, model_for
from rag.storage import repository


def ingest(path: Path, settings: Settings) -> IngestResult:
    document = load_txt(path)
    with repository.collection(settings.database_url) as connection:
        active = repository.profile(connection)
        existing = repository.document_version(connection, str(document.path))
        model = model_for(settings, active, ingest=True)
        if existing is not None and existing.sha256 == document.sha256:
            return IngestResult(existing.document_id, "skipped")
    digest = check_digest(model, active)
    chunks = chunk_text(
        document.text, size=settings.chunking.size, overlap=settings.chunking.overlap
    )
    vectors = model.embed([chunk.content for chunk in chunks], query=False)
    dimensions = len(vectors[0])
    if active is not None and active.embedding.dimensions != dimensions:
        raise RagError("Embedding dimensions changed; use rag reindex.")
    if model.digest() != digest:
        raise RagError(
            "Embedding model changed during ingestion; retry with a stable model."
        )
    desired = repository.Profile(
        EmbeddingProfile(
            settings.embedding_model,
            digest,
            dimensions,
            settings.document_prefix,
            settings.query_prefix,
        ),
        settings.chunking,
    )
    return repository.store(
        settings.database_url, document, chunks, vectors, desired, expected=existing
    )
