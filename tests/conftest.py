import json
import os
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo


@pytest.fixture
def database_url() -> Iterator[str]:
    admin_url = os.environ.get("RAG_TEST_DATABASE_URL")
    if not admin_url:
        pytest.skip(
            "Set RAG_TEST_DATABASE_URL to run real PostgreSQL integration tests"
        )
    name = f"rag_test_{uuid4().hex}"
    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield make_conninfo(admin_url, dbname=name)
    finally:
        with psycopg.connect(admin_url, autocommit=True) as admin:
            admin.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name))
            )


@pytest.fixture
def ollama_server() -> Iterator[tuple[str, list[dict[str, object]], dict[str, object]]]:
    requests: list[dict[str, object]] = []
    state: dict[str, object] = {"vectors": [[1.0, 0.0]], "digest": "test-digest"}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            models = [{"name": "test:v1", "digest": state["digest"]}]
            if state.get("new_model"):
                models.append({"name": "test:v2", "digest": "test-digest-v2"})
            self.respond({"models": models})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            if self.path == "/api/chat":
                reply = state.get("chat_reply")
                if reply is None:
                    self.send_error(503)
                    return
                self.respond(
                    {
                        "done": True,
                        "done_reason": state.get("chat_done_reason", "stop"),
                        "message": {"content": json.dumps(reply)},
                    }
                )
                return
            if state.get("incomplete_response"):
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b'{"embeddings":')
                return
            hook = state.get("embed_hook")
            if callable(hook):
                hook(body)
            if body["model"] == "test:v2":
                vectors = state.get(
                    "new_vectors", [[1.0, 0.0, 0.0]] * len(body["input"])
                )
                self.respond({"model": "test:v2", "embeddings": vectors})
                return
            vectors = state["vectors"]
            if vectors is None:
                vectors = [
                    [1.0, 0.0]
                    if any(w in text.lower() for w in ("bird", "fly", "flight"))
                    else [0.0, 1.0]
                    for text in body["input"]
                ]
            self.respond({"model": "test:v1", "embeddings": vectors})

        def respond(self, body: object) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
