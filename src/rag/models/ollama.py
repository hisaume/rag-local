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


def request_json(
    url: str, body: dict[str, object] | None = None, *, timeout: int = 120
) -> dict[str, object]:
    data = None if body is None else json.dumps(body).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except OSError, ValueError, HTTPException, RecursionError:
        raise RagError(
            "Ollama request failed; check OLLAMA_BASE_URL, model availability, and input length."
        ) from None
    if not isinstance(result, dict):
        raise RagError("Ollama returned an invalid response.")
    return result


def installed_models(endpoint: str, *, timeout: int = 120) -> dict[str, str]:
    models = request_json(endpoint_url(endpoint) + "/api/tags", timeout=timeout).get(
        "models"
    )
    if not isinstance(models, list):
        raise RagError("Ollama returned an invalid model list.")
    return {
        entry["name"]: entry["digest"]
        for entry in models
        if isinstance(entry, dict)
        and isinstance(entry.get("name"), str)
        and isinstance(entry.get("digest"), str)
        and entry["digest"]
    }


def model_tag(name: str) -> str:
    return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"
