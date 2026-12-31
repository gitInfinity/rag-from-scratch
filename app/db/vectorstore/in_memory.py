from app.core.similarity import cosine
from app.core.types import Chunk, ScoredChunk


class InMemoryVectorStore:
    """Brute-force cosine search in plain Python. Fine for small data and for tests."""

    def __init__(self) -> None:
        self._items: list[tuple[Chunk, list[float]]] = []

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must be the same length")
        self._items.extend(zip(chunks, vectors, strict=True))

    def search(self, vector: list[float], k: int) -> list[ScoredChunk]:
        scored = [ScoredChunk(chunk=c, score=cosine(vector, v)) for c, v in self._items]
        return sorted(scored, key=lambda s: s.score, reverse=True)[:k]
