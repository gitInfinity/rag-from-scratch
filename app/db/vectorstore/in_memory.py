import math

from app.core.types import Chunk, ScoredChunk


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class InMemoryVectorStore:
    """Brute-force cosine search in plain Python. Fine for small data and for tests."""

    def __init__(self) -> None:
        self._items: list[tuple[Chunk, list[float]]] = []

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must be the same length")
        self._items.extend(zip(chunks, vectors, strict=True))

    def search(self, vector: list[float], k: int) -> list[ScoredChunk]:
        scored = [ScoredChunk(chunk=c, score=_cosine(vector, v)) for c, v in self._items]
        return sorted(scored, key=lambda s: s.score, reverse=True)[:k]
