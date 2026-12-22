from typing import Protocol

from app.core.types import Chunk, ScoredChunk


class VectorStore(Protocol):
    """Stores chunk vectors and finds the nearest ones."""

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    def search(self, vector: list[float], k: int) -> list[ScoredChunk]: ...
