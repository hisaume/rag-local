import os

from dotenv import load_dotenv


def database_url() -> str:
    load_dotenv()
    value = os.environ.get("DATABASE_URL", "").strip()
    if not value:
        raise ValueError(
            "Set DATABASE_URL in the environment or .env before running rag init."
        )
    return value
