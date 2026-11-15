import argparse
import sys

import psycopg

from rag.config import database_url
from rag.storage.database import SchemaError, initialise


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag")
    parser.add_argument("command", choices=["init"])
    parser.parse_args()
    try:
        initialise(database_url())
    except (ValueError, SchemaError) as error:
        print(f"Could not initialise database: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    except psycopg.Error:
        print(
            "Could not initialise database: check PostgreSQL availability, DATABASE_URL, and pgvector installation and permissions.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    print("Database initialised.")
