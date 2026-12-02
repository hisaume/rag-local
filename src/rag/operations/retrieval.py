from rag.config import Settings
from rag.domain import RagError, SearchResult
from rag.operations.profiles import check_digest, model_for
from rag.storage import repository


def search(query: str, settings: Settings, *, top_k: int = 5) -> list[SearchResult]:
    if not query.strip() or "\x00" in query:
        raise RagError(
            "Search query must contain nonempty text without NUL characters."
        )
    if top_k <= 0:
        raise RagError("Search --top-k must be positive.")
    with repository.collection(settings.database_url) as connection:
        active = repository.profile(connection)
        if active is None or not repository.has_documents(connection):
            return []
    model = model_for(settings, active, ingest=False)
    digest = check_digest(model, active)
    vector = model.embed([query], query=True)[0]
    if len(vector) != active.embedding.dimensions:
        raise RagError(
            "Query vector dimensions differ from the active profile; use rag reindex."
        )
    if model.digest() != digest:
        raise RagError(
            "Embedding model changed during search; retry with a stable model."
        )
    return repository.search(settings.database_url, active.embedding, vector, top_k)
