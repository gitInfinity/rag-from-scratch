from app.core.types import ScoredChunk
from app.rag.embedding.base import Embedder
from app.db.vectorstore.base import VectorStore


class DenseRetriever:
    """Embeds the query and searches the vector store."""

    def __init__(self, embedder: Embedder, store: VectorStore):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        [vector] = self.embedder.embed([query])
        return self.store.search(vector, k)
