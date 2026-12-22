import logging

from app.core.types import ScoredChunk
from app.rag.retrieval.base import Retriever
from app.rag.retrieval.fusion import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Runs several retrievers (e.g. semantic + keyword) and merges their results.

    If one retriever fails, the error is logged and the others' results are still used.
    """

    def __init__(self, retrievers: list[Retriever], weights: list[float] | None = None, candidates: int | None = None):
        self.retrievers = retrievers
        self.weights = weights or [1.0] * len(retrievers)
        self.candidates = candidates  # how many results to ask each retriever for (default: k)

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        result_lists, weights = [], []
        for retriever, weight in zip(self.retrievers, self.weights, strict=True):
            try:
                result_lists.append(retriever.retrieve(query, self.candidates or k))
                weights.append(weight)
            except Exception:
                logger.exception("%s failed, continuing without it", type(retriever).__name__)
        if not result_lists:
            raise RuntimeError("every retriever failed")
        return reciprocal_rank_fusion(result_lists, weights)[:k]
