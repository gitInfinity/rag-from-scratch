"""Embeddings from a local Ollama server. Setup: `ollama pull nomic-embed-text`."""

import json
import urllib.error
import urllib.request


class OllamaEmbedder:
    """Embeds texts in batches with an Ollama model.

    nomic-embed-text works best when each text says what it is for, so make two of these:
    one with prefix="search_document: " for indexing, one with prefix="search_query: " for questions.
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        prefix: str = "",
        base_url: str = "http://localhost:11434",
        batch_size: int = 64,
        timeout: float = 120,
    ):
        self.model = model
        self.prefix = prefix
        self.url = f"{base_url.rstrip('/')}/api/embed"
        self.batch_size = batch_size
        self.timeout = timeout  # seconds per batch; the first one also loads the model

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for i in range(0, len(texts), self.batch_size):
            vectors.extend(self.embed_batch([self.prefix + text for text in texts[i : i + self.batch_size]]))
        return vectors

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        # truncate=False: text that is too long is an error, instead of Ollama silently cutting it.
        body = json.dumps({"model": self.model, "input": texts, "truncate": False}).encode()
        request = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)["embeddings"]
        except urllib.error.HTTPError as e:  # Ollama explains the problem in the body
            raise RuntimeError(f"Ollama error {e.code}: {e.read().decode(errors='replace')}") from e
        except urllib.error.URLError as e:
            raise ConnectionError(f"could not reach Ollama at {self.url}: {e.reason}") from e
