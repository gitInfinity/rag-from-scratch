from typing import Protocol

from app.core.types import ScoredChunk


class Retriever(Protocol):
    """Finds candidate chunks for a query."""

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]: ...
