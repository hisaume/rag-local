import os

import psycopg
from dotenv import load_dotenv

from rag.config import EmbeddingSettings, Settings, configured_chunking, database_url
from rag.domain import RagError
from rag.models.ollama import installed_models, model_tag
from rag.storage import repository
from rag.storage.database import transaction


def status() -> list[str]:
    load_dotenv()
    lines = []
    snapshot = None
    try:
        with transaction(database_url()) as connection:
            lines.append("PostgreSQL: available")
            migrating = repository.migration_active(connection)
            lines.append("Reindex: in progress" if migrating else "Reindex: idle")
            snapshot = repository.inspect_collection(connection)
            if snapshot is None:
                lines.append("Collection: not initialized (run rag init)")
            else:
                lines.append("Collection: initialized")
                lines.append(
                    f"Documents: {snapshot.documents} | Chunks: {snapshot.chunks}"
                )
                if snapshot.active is None:
                    lines.append("Active embedding: none")
                else:
                    embedding = snapshot.active.embedding
                    chunking = snapshot.active.chunking
                    lines.extend(
                        (
                            f"Active embedding: {embedding.model} | {embedding.dimensions} dimensions | digest {embedding.digest or 'unknown'}",
                            f"Active prefixes: document {embedding.document_prefix!r} | query {embedding.query_prefix!r}",
                            f"Active chunking: {chunking.chunker_id} | size {chunking.size} | overlap {chunking.overlap}",
                        )
                    )
    except (ValueError, RagError) as error:
        label = "Collection" if lines else "PostgreSQL"
        lines.append(f"{label}: unavailable ({error})")
    except psycopg.errors.LockNotAvailable:
        lines.append("Collection: busy (retry status)")
    except psycopg.Error:
        label = "Collection" if lines else "PostgreSQL"
        lines.append(
            f"{label}: unavailable (check DATABASE_URL and database permissions)"
        )

    configured = EmbeddingSettings.load()
    try:
        models = installed_models(configured.endpoint, timeout=3)
    except ValueError, RagError:
        models = None
    lines.append(
        "Ollama: unavailable (check OLLAMA_BASE_URL)"
        if models is None
        else "Ollama: available"
    )
    generation = os.environ.get("GENERATION_MODEL", Settings.generation_model).strip()
    for label, model in (
        ("Embedding model", configured.model),
        ("Generation model", generation),
    ):
        availability = (
            "unknown"
            if models is None
            else "installed"
            if model_tag(model) in models
            else "not installed"
        )
        lines.append(
            f"{label}: {model} ({availability})"
            if model
            else f"{label}: not configured"
        )

    try:
        desired_chunking = configured_chunking()
    except RagError as error:
        desired_chunking = None
        lines.append(f"Configured chunking: invalid ({error})")

    if snapshot is not None and snapshot.active is not None:
        active = snapshot.active
        embedding = active.embedding
        if (configured.model, configured.document_prefix, configured.query_prefix) != (
            embedding.model,
            embedding.document_prefix,
            embedding.query_prefix,
        ):
            search = "incompatible (align the model and prefixes, or run rag reindex)"
        elif models is None:
            search = "unknown (Ollama unavailable)"
        elif model_tag(configured.model) not in models:
            search = "unavailable (embedding model not installed)"
        elif models[model_tag(configured.model)] != embedding.digest:
            search = "incompatible (embedding digest changed)"
        else:
            search = "compatible"
        ingest = search
        if desired_chunking != active.chunking:
            ingest = f"incompatible (chunking settings differ; search compatibility: {search})"
        elif migrating:
            ingest = "paused (reindex in progress)"
        lines.extend((f"Search profile: {search}", f"Ingest profile: {ingest}"))
    return lines
