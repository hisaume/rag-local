import json
from http.client import HTTPException
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from rag.domain import RagError


def endpoint_url(endpoint: str) -> str:
    parsed = urlsplit(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise RagError("OLLAMA_BASE_URL must be an HTTP or HTTPS endpoint.")
    return endpoint.rstrip("/")


def request_json(url: str, body: dict[str, object] | None = None) -> dict[str, object]:
    data = None if body is None else json.dumps(body).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
    except OSError, ValueError, HTTPException, RecursionError:
        raise RagError(
            "Ollama request failed; check OLLAMA_BASE_URL, model availability, and input length."
        ) from None
    if not isinstance(result, dict):
        raise RagError("Ollama returned an invalid response.")
    return result
