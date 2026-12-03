# Local RAG Knowledge Base

Search your own documents and ask questions that come with source references.

## ✨ What it does

- Import a file or a folder of text, Markdown, text-based PDFs, and Word documents.
- Find passages by meaning and see where they came from.
- Ask a question in plain language or connect a compatible AI app through MCP.

## 📦 Get started

You’ll need [uv](https://docs.astral.sh/uv/), Docker with Compose, and
[Ollama](https://ollama.com/) running on your computer. The project uses
Python 3.14, which uv can install for you.

Open a terminal in the project folder and run the setup commands.

```bash
uv sync --locked
test -f .env || cp .env.example .env
docker compose up -d --wait
ollama pull nomic-embed-text:v1.5
uv run --locked rag init
```

Pick a document you know well, then replace the path and query below with your own.

```bash
uv run --locked rag ingest "/path/to/your/document.pdf"
uv run --locked rag search "a topic covered in your document"
```

You should see a passage and its filename, with a page, line, or paragraph
reference when available. For a written answer, install the chat model and run
`rag ask`.

```bash
ollama pull qwen3:4b-instruct
uv run --locked rag ask "a question your document can answer"
```

## 💬 Common questions

**Can I import a folder?** Yes. Give `rag ingest` the folder path to import
supported files in it and its subfolders. Run it again to pick up edits and new
files.

**Where are my documents processed?** The CLI uses PostgreSQL and Ollama on
your machine with the default setup. If you connect an AI app through MCP,
that app receives the passages it requests.

**How do I connect an AI app or check my setup?** See the
[local usage guide](docs/README.md) for MCP setup, troubleshooting, and
switching embedding models.

## License

The project is [MIT-licensed](LICENSE). The bundled [Nomic tokenizer](src/rag/documents/assets/NOTICE.md)
is distributed under the [Apache License 2.0](src/rag/documents/assets/LICENSE).
