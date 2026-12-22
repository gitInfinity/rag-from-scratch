from app.core.types import ScoredChunk
from app.db.vectorstore.base import VectorStore
from app.rag.embedding.base import Embedder


class DenseRetriever:
    """Semantic search: embeds the query and searches the vector store."""

    def __init__(self, embedder: Embedder, store: VectorStore):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        [vector] = self.embedder.embed([query])
        return self.store.search(vector, k)
