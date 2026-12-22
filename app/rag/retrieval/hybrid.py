from app.core.types import ScoredChunk
from app.rag.retrieval.base import Retriever
from app.rag.retrieval.fusion import reciprocal_rank_fusion


class HybridRetriever:
    """Runs several retrievers (e.g. semantic + keyword) and merges their results with reciprocal rank fusion."""

    def __init__(
        self,
        retrievers: list[Retriever],
        weights: list[float] | None = None,
        candidates_per_retriever: int | None = None,
        rrf_k: int = 60,
    ):
        if not retrievers:
            raise ValueError("need at least one retriever")
        self.retrievers = retrievers
        self.weights = weights
        self.candidates_per_retriever = candidates_per_retriever
        self.rrf_k = rrf_k

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        n = self.candidates_per_retriever or k
        result_lists = [r.retrieve(query, n) for r in self.retrievers]
        return reciprocal_rank_fusion(result_lists, self.weights, self.rrf_k)[:k]
