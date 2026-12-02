import pytest

from rag.domain import RagError
from rag.models import embeddings


def test_real_http_contract(
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, requests, _ = ollama_server
    model = embeddings.Ollama(url, "test:v1", "search_document:", "search_query:")
    assert model.digest() == "test-digest"
    assert model.embed(["Birds fly."], query=False) == [[1.0, 0.0]]
    assert model.embed(["Flying animals?"], query=True) == [[1.0, 0.0]]
    assert requests == [
        {
            "model": "test:v1",
            "input": ["search_document: Birds fly."],
            "truncate": False,
        },
        {
            "model": "test:v1",
            "input": ["search_query: Flying animals?"],
            "truncate": False,
        },
    ]


@pytest.mark.parametrize(
    "vectors",
    [[], [[0, 0]], [[1, float("nan")]], [[1], [1, 2]], [["bad", 1]], [[True, 1]]],
)
def test_invalid_vectors(
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
    vectors: object,
) -> None:
    url, _, state = ollama_server
    state["vectors"] = vectors
    model = embeddings.Ollama(url, "test:v1", "", "")
    with pytest.raises(RagError):
        model.embed(["one"], query=False)


def test_incomplete_http_response_is_an_actionable_error(
    ollama_server: tuple[str, list[dict[str, object]], dict[str, object]],
) -> None:
    url, _, state = ollama_server
    state["incomplete_response"] = True
    model = embeddings.Ollama(url, "test:v1", "", "")
    with pytest.raises(RagError, match="Ollama request failed"):
        model.embed(["Birds fly."], query=False)
