import argparse
import sys
from collections import Counter
from pathlib import Path

import psycopg

from rag.config import EmbeddingSettings, Settings, database_url
from rag.documents.ingestion import ingest_path
from rag.domain import ImportReport, InsufficientEvidence, RagError, SourceReference
from rag.operations.answering import ask
from rag.operations.reindex import reindex
from rag.operations.retrieval import search
from rag.operations.status import status
from rag.storage.database import SchemaError, initialise
from rag.storage.repository import delete_document, list_documents


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    commands.add_parser("list")
    commands.add_parser("status")
    commands.add_parser("mcp")
    reindex_parser = commands.add_parser("reindex")
    reindex_parser.add_argument("--embedding-model", required=True)
    delete_parser = commands.add_parser("delete")
    delete_parser.add_argument("document_id", type=int)
    ingest_parser = commands.add_parser("ingest")
    ingest_parser.add_argument("path", type=Path)
    search_parser = commands.add_parser("search")
    search_parser.add_argument("query")
    search_parser.add_argument("--top-k", type=int, default=5)
    ask_parser = commands.add_parser("ask")
    ask_parser.add_argument("question")
    args = parser.parse_args()
    try:
        if args.command == "init":
            initialise(database_url())
            print("Database initialised.")
        elif args.command == "mcp":
            from rag.mcp_server import serve

            serve()
        elif args.command == "status":
            print("\n".join(status()))
        elif args.command == "reindex":
            migration = reindex(
                database_url(), EmbeddingSettings.load(args.embedding_model)
            )
            if migration is None:
                print(
                    "No active embedding profile. The first import will establish it."
                )
            else:
                profile = migration.profile
                print(
                    f"Reindexed {migration.chunks} chunks with {profile.model} ({profile.dimensions} dimensions)."
                )
                print(
                    "Match these settings in the environment or .env before searching or importing:"
                )
                print(f"EMBEDDING_MODEL={profile.model!r}")
                print(f"DOCUMENT_PREFIX={profile.document_prefix!r}")
                print(f"QUERY_PREFIX={profile.query_prefix!r}")
        elif args.command == "ingest":
            if not _print_import_report(ingest_path(args.path, Settings.load())):
                raise SystemExit(1)
        elif args.command == "list":
            documents = list_documents(database_url())
            if not documents:
                print("No documents.")
            for document in documents:
                print(
                    f"document {document.document_id} | {document.filename} | chunks {document.chunk_count} | updated {document.updated_at.isoformat()} | {document.source_path}"
                )
        elif args.command == "delete":
            delete_document(database_url(), args.document_id)
            print(f"Deleted document {args.document_id}.")
        elif args.command == "ask":
            answer = ask(args.question, Settings.load())
            if isinstance(answer, InsufficientEvidence):
                print("Insufficient evidence to answer the question.")
            else:
                print(answer.text)
                print("\nSources:")
                for reference in answer.references:
                    print(f"- {_format_reference(reference)}")
        else:
            results = search(args.query, Settings.load(), top_k=args.top_k)
            if not results:
                print("No matching passages.")
            for result in results:
                print(
                    f"{_format_reference(result.reference)} | cosine distance {result.distance:.6f}"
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


def _format_reference(reference: SourceReference) -> str:
    location = reference.location
    label = f" | {location.unit}s {location.start}-{location.end}" if location else ""
    return f"{reference.filename} | document {reference.document_id} | chunk {reference.chunk_index}{label}"


def _print_import_report(report: ImportReport) -> bool:
    actions = {
        "imported": "Imported",
        "updated": "Updated",
        "skipped": "Skipped unchanged",
    }
    for entry in report.entries:
        prefix = f"{entry.path}: " if report.folder else ""
        if entry.status == "failed":
            print(f"{prefix}{entry.reason}", file=sys.stderr)
        elif entry.document_id is None:
            print(f"{prefix}Skipped ({entry.reason})")
        else:
            print(f"{prefix}{actions[entry.status]} document {entry.document_id}.")
        for warning in entry.warnings:
            print(f"{entry.path}: {warning}", file=sys.stderr)
    counts = Counter(entry.status for entry in report.entries)
    if report.folder:
        print(
            " | ".join(
                f"{status.title()}: {counts[status]}"
                for status in ("imported", "updated", "skipped", "failed")
            )
        )
    if report.abort_reason:
        print(f"Import stopped at {report.abort_reason}", file=sys.stderr)
    return not counts["failed"] and report.abort_reason is None
