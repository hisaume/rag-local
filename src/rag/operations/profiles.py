from rag.config import Settings
from rag.domain import RagError
from rag.models.embeddings import Ollama
from rag.storage.repository import Profile


def model_for(settings: Settings, active: Profile | None, *, ingest: bool) -> Ollama:
    if active is not None:
        embedding = active.embedding
        if (
            settings.embedding_model,
            settings.document_prefix,
            settings.query_prefix,
        ) != (embedding.model, embedding.document_prefix, embedding.query_prefix):
            raise RagError(
                "Embedding profile mismatch; align model and prefixes with the database or use rag reindex."
            )
        if ingest and settings.chunking != active.chunking:
            raise RagError(
                "Chunking profile mismatch; restore the recorded settings. Re-chunking requires source files."
            )
    model = Ollama(
        settings.ollama_url,
        settings.embedding_model,
        settings.document_prefix,
        settings.query_prefix,
    )
    return model


def check_digest(model: Ollama, active: Profile | None) -> str:
    digest = model.digest()
    if active is not None and active.embedding.digest != digest:
        raise RagError(
            "Embedding model digest changed; restore the original model or use rag reindex."
        )
    return digest
