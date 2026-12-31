"""Most tests use a small fake server. The last one needs a real Ollama with nomic-embed-text:
RAG_TEST_OLLAMA_URL=http://localhost:11434 uv run pytest tests/rag/test_ollama_embedder.py
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.core.similarity import cosine
from app.rag.embedding.ollama import OllamaEmbedder

OLLAMA_URL = os.getenv("RAG_TEST_OLLAMA_URL")


@pytest.fixture
def server():
    """Embeds each text as [its length], or returns an error for the model "missing"."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append((self.path, body))
            missing = body["model"] == "missing"
            reply = {"error": "model not found"} if missing else {"embeddings": [[len(t)] for t in body["input"]]}
            self.send_response(404 if missing else 200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        http.requests = []
        http.url = f"http://127.0.0.1:{http.server_port}"
        threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        yield http
        http.shutdown()


def test_sends_batches_and_keeps_the_order(server):
    vectors = OllamaEmbedder(base_url=server.url, batch_size=2).embed(["a", "bb", "ccc", "dddd", "eeeee"])
    assert vectors == [[1], [2], [3], [4], [5]]
    assert [body["input"] for _, body in server.requests] == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]


def test_request_has_the_model_prefix_and_no_silent_truncation(server):
    OllamaEmbedder(model="m", prefix="search_query: ", base_url=server.url + "/").embed(["hi"])
    assert server.requests == [("/api/embed", {"model": "m", "input": ["search_query: hi"], "truncate": False})]


def test_no_texts_makes_no_request(server):
    assert OllamaEmbedder(base_url=server.url).embed([]) == []
    assert server.requests == []


def test_ollama_error_message_is_kept(server):
    with pytest.raises(RuntimeError, match="Ollama error 404.*model not found"):
        OllamaEmbedder(model="missing", base_url=server.url).embed(["hi"])


def test_unreachable_server_says_so():
    with pytest.raises(ConnectionError, match="could not reach Ollama"):
        OllamaEmbedder(base_url="http://127.0.0.1:1", timeout=5).embed(["hi"])


@pytest.mark.skipif(not OLLAMA_URL, reason="RAG_TEST_OLLAMA_URL is not set")
def test_real_model_puts_related_texts_closer():
    [question] = OllamaEmbedder(prefix="search_query: ", base_url=OLLAMA_URL).embed(["What is the capital of France?"])
    documents = OllamaEmbedder(prefix="search_document: ", base_url=OLLAMA_URL)
    paris, bananas = documents.embed(["Paris is the French capital.", "Bananas are yellow."])
    assert len(question) == 768
    assert cosine(question, paris) > cosine(question, bananas)
    with pytest.raises(RuntimeError, match="context length"):
        documents.embed(["word " * 3000])
