import json
import math
from http.client import HTTPException
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from rag.domain import RagError


class Ollama:
    def __init__(
        self, endpoint: str, model: str, document_prefix: str, query_prefix: str
    ) -> None:
        parsed = urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise RagError("OLLAMA_BASE_URL must be an HTTP or HTTPS endpoint.")
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix

    def _request(
        self, path: str, body: dict[str, object] | None = None
    ) -> dict[str, object]:
        data = None if body is None else json.dumps(body).encode()
        request = Request(
            self.endpoint + path,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=120) as response:
                result = json.load(response)
        except OSError, URLError, ValueError, HTTPException:
            raise RagError(
                "Ollama request failed; check OLLAMA_BASE_URL, model availability, and input length (truncation is disabled)."
            ) from None
        if not isinstance(result, dict):
            raise RagError("Ollama returned an invalid response.")
        return result

    def digest(self) -> str:
        models = self._request("/api/tags").get("models")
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
        response = self._request(
            "/api/embed", {"model": self.model, "input": inputs, "truncate": False}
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
