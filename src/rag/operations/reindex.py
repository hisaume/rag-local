from dataclasses import dataclass

from rag.config import EmbeddingSettings
from rag.domain import EmbeddingProfile, RagError
from rag.models.embeddings import Ollama
from rag.storage import migration, repository


@dataclass(frozen=True)
class ReindexResult:
    chunks: int
    profile: EmbeddingProfile


def reindex(url: str, settings: EmbeddingSettings) -> ReindexResult | None:
    if not settings.model:
        raise RagError("--embedding-model must not be empty.")
    with migration.migration_session(url) as connection:
        with connection.transaction():
            if repository.profile(connection) is None:
                return None
        model = Ollama(
            settings.endpoint,
            settings.model,
            settings.document_prefix,
            settings.query_prefix,
        )
        digest = model.digest()
        dimensions = 0
        staged = 0
        for batch in migration.chunk_batches(connection):
            vectors = model.embed([text for _, text in batch], query=False)
            if model.digest() != digest:
                raise RagError(
                    "Embedding model changed during reindex; retry with a stable model."
                )
            if not dimensions:
                dimensions = len(vectors[0])
                migration.create_staging(connection, dimensions)
            if len(vectors[0]) != dimensions:
                raise RagError("Embedding dimensions changed during reindex.")
            migration.stage_batch(
                connection, [chunk_id for chunk_id, _ in batch], vectors
            )
            staged += len(batch)

        if not dimensions:
            dimensions = len(model.embed(["Dimension probe"], query=False)[0])
            migration.create_staging(connection, dimensions)
        if model.digest() != digest:
            raise RagError(
                "Embedding model changed during reindex; retry with a stable model."
            )

        target = EmbeddingProfile(
            settings.model,
            digest,
            dimensions,
            settings.document_prefix,
            settings.query_prefix,
        )
        migration.promote(connection, target, staged)
        return ReindexResult(staged, target)
