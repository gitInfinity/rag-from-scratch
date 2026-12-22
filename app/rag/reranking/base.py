from typing import Protocol

from app.core.types import ScoredChunk


class Reranker(Protocol):
    """Reorders retrieved chunks and keeps the best top_n."""

    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]: ...
