import argparse
import sys
from pathlib import Path

import psycopg

from rag.config import Settings, database_url
from rag.documents.ingestion import ingest
from rag.domain import RagError
from rag.operations.retrieval import search
from rag.storage.database import SchemaError, initialise


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    ingest_parser = commands.add_parser("ingest")
    ingest_parser.add_argument("path", type=Path)
    search_parser = commands.add_parser("search")
    search_parser.add_argument("query")
    search_parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    try:
        if args.command == "init":
            initialise(database_url())
            print("Database initialised.")
        elif args.command == "ingest":
            document_id = ingest(args.path, Settings.load())
            print(f"Imported document {document_id}.")
        else:
            results = search(args.query, Settings.load(), top_k=args.top_k)
            if not results:
                print("No matching passages.")
            for result in results:
                print(
                    f"{result.filename} | document {result.document_id} | chunk {result.chunk_index} | lines {result.line_start}-{result.line_end} | cosine distance {result.distance:.6f}"
                )
                print(result.content)
                print()
    except (ValueError, SchemaError, RagError) as error:
        print(f"Could not {args.command}: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    except psycopg.Error:
        print(
            f"Could not {args.command}: check PostgreSQL availability, DATABASE_URL, schema, and pgvector installation and permissions.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
