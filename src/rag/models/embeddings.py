import math

from rag.domain import RagError
from rag.models.ollama import endpoint_url, request_json


class Ollama:
    def __init__(
        self, endpoint: str, model: str, document_prefix: str, query_prefix: str
    ) -> None:
        self.endpoint = endpoint_url(endpoint)
        self.model = model
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix

    def digest(self) -> str:
        models = request_json(self.endpoint + "/api/tags").get("models")
        if isinstance(models, list):
            name = self.model if ":" in self.model else self.model + ":latest"
            for entry in models:
                if isinstance(entry, dict) and entry.get("name") == name:
                    digest = entry.get("digest")
                    if isinstance(digest, str) and digest:
                        return digest
        raise RagError(
            "Configured embedding model is not installed locally; pull EMBEDDING_MODEL with Ollama."
        )

    def embed(self, texts: list[str], *, query: bool) -> list[list[float]]:
        prefix = self.query_prefix if query else self.document_prefix
        inputs = [f"{prefix} {text}" if prefix else text for text in texts]
        response = request_json(
            self.endpoint + "/api/embed",
            {"model": self.model, "input": inputs, "truncate": False},
        )
        raw = response.get("embeddings")
        if not isinstance(raw, list) or len(raw) != len(texts) or not raw:
            raise RagError("Ollama returned the wrong number of embeddings.")
        vectors: list[list[float]] = []
        for vector in raw:
            if (
                not isinstance(vector, list)
                or not vector
                or any(type(v) not in (int, float) for v in vector)
            ):
                raise RagError("Ollama returned an invalid embedding.")
            values = [float(value) for value in vector]
            if any(not math.isfinite(v) for v in values) or not any(values):
                raise RagError("Ollama returned a non-finite or zero embedding.")
            if vectors and len(values) != len(vectors[0]):
                raise RagError("Ollama returned inconsistent embedding dimensions.")
            vectors.append(values)
        return vectors
