import os
from dataclasses import dataclass

from dotenv import load_dotenv

from rag.documents.chunking import CHUNKER_ID
from rag.domain import ChunkingProfile, RagError


def database_url() -> str:
    load_dotenv()
    value = os.environ.get("DATABASE_URL", "").strip()
    if not value:
        raise ValueError(
            "Set DATABASE_URL in the environment or .env before running rag init."
        )
    return value


@dataclass(frozen=True)
class Settings:
    database_url: str
    ollama_url: str
    embedding_model: str
    document_prefix: str
    query_prefix: str
    chunking: ChunkingProfile
    generation_model: str = "qwen3:4b-instruct"

    @classmethod
    def load(cls) -> Settings:
        url = database_url()
        try:
            size = int(os.environ.get("CHUNK_SIZE", "500"))
            overlap = int(os.environ.get("CHUNK_OVERLAP", "75"))
        except ValueError:
            raise RagError("CHUNK_SIZE and CHUNK_OVERLAP must be integers.") from None
        if size <= 0 or not 0 <= overlap < size:
            raise RagError(
                "CHUNK_SIZE must be positive; CHUNK_OVERLAP must be nonnegative and smaller."
            )
        model = os.environ.get("EMBEDDING_MODEL", "nomic-embed-text:v1.5").strip()
        if not model:
            raise RagError("EMBEDDING_MODEL must not be empty.")
        return cls(
            url,
            os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
            model,
            os.environ.get("DOCUMENT_PREFIX", "search_document:"),
            os.environ.get("QUERY_PREFIX", "search_query:"),
            ChunkingProfile(size, overlap, CHUNKER_ID),
            os.environ.get("GENERATION_MODEL", cls.generation_model).strip(),
        )
