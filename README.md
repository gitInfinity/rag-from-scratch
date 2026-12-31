# rag-from-scratch

A retrieval-augmented generation (RAG) pipeline in Python, built without RAG frameworks such as LangChain or LlamaIndex. Chunking, BM25, rank fusion and the pipeline itself are written by hand, and each stage can be swapped for another.

**Status: in progress.** Indexing and search work with a local embedding model. Still to do:

- **Answer generation:** the interface and prompt exist, but no language model is connected yet.
- **Running the API:** the FastAPI app is built and tested, but has no start command until there is a model to answer with.
- **Postgres:** the pgvector and full-text search code is written, but has not been run against a real database yet.

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        A[Load files] --> B[Chunk] --> C[Embed] --> D[(Vector store)]
        B --> E[(Keyword index)]
    end
    subgraph Answering
        Q[Question] --> R[Retrieve] --> K[Rerank] --> P[Build prompt] --> G[Generate]
    end
    D --> R
    E --> R
```

| Stage | Available now |
|---|---|
| Load | `.txt` and `.md` files |
| Chunk | Fixed size, Markdown-aware, semantic |
| Embed | Ollama (`nomic-embed-text` by default) |
| Store | In memory, Postgres with pgvector |
| Keyword search | BM25 in memory, Postgres full-text search |
| Retrieve | Semantic, keyword, or both merged with reciprocal rank fusion |
| Rerank | Placeholder that keeps the retriever's order |
| Generate | Interface only |

Each stage is a small interface (a Python `Protocol`), and the pipeline in [`app/rag/pipeline.py`](app/rag/pipeline.py) only knows those interfaces. Every stage is timed, logged and recorded in a trace, and an error names the stage that failed.

### The three chunkers

- **[Fixed size](app/rag/chunking/fixed_size.py)** cuts text into overlapping windows of characters. It is the baseline to compare the others against.
- **[Markdown](app/rag/chunking/markdown.py)** splits at headings, keeps code blocks whole when they fit, and starts each chunk with its heading path, such as `Guide > Streaming`.
- **[Semantic](app/rag/chunking/semantic.py)** embeds each sentence and starts a new chunk where the meaning changes most.

## Try it

You need Python 3.12+, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) running.

```bash
git clone https://github.com/gitInfinity/rag-from-scratch.git
cd rag-from-scratch
uv sync
ollama pull nomic-embed-text
```

Save this as `example.py` in the project folder. It indexes this README and searches it by meaning and by keyword:

```python
from app.db.keyword.bm25 import BM25Index
from app.db.vectorstore.in_memory import InMemoryVectorStore
from app.rag.chunking.markdown import MarkdownChunker
from app.rag.embedding.ollama import OllamaEmbedder
from app.rag.ingestion.text_loader import TextFileLoader
from app.rag.pipeline import IndexingPipeline
from app.rag.retrieval.dense import DenseRetriever
from app.rag.retrieval.hybrid import HybridRetriever
from app.rag.retrieval.keyword import KeywordRetriever

store, keywords = InMemoryVectorStore(), BM25Index()
# nomic-embed-text expects a prefix saying what each text is for.
documents = OllamaEmbedder(prefix="search_document: ")
questions = OllamaEmbedder(prefix="search_query: ")

IndexingPipeline(TextFileLoader(), MarkdownChunker(), documents, store, keywords).run("README.md")

retriever = HybridRetriever([DenseRetriever(questions, store), KeywordRetriever(keywords)])
for result in retriever.retrieve("How do I run the tests?", k=3):
    print(f"{result.score:.3f}  {result.chunk.metadata['heading_path']}")
```

```bash
uv run example.py
```

## Tests

```bash
uv run pytest
```

The tests run offline with fake models. Those that need a real service are skipped unless you set its address:

| Variable | Example | Needs |
|---|---|---|
| `RAG_TEST_OLLAMA_URL` | `http://localhost:11434` | Ollama with `nomic-embed-text` |
| `RAG_TEST_DATABASE_URL` | `postgresql://rag:rag@localhost:5432/rag` | `docker compose up -d` |

## Project layout

```text
app/
  api/    FastAPI routes and error responses
  core/   settings, logging, tracing, shared types
  db/     vector stores and keyword indexes
  rag/    one folder per pipeline stage, plus pipeline.py
tests/    mirrors app/
```
