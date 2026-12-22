from app.core.types import ScoredChunk


class PassthroughReranker:
    """Keeps the retriever's order. Use it until a real reranker is plugged in."""

    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        return candidates[:top_n]
