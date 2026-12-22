from typing import Protocol

from app.core.types import Chunk, ScoredChunk


class KeywordIndex(Protocol):
    """Indexes chunk text and finds chunks that share words with a query."""

    def add(self, chunks: list[Chunk]) -> None: ...

    def search(self, query: str, k: int) -> list[ScoredChunk]: ...
