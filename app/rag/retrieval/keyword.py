from app.core.types import ScoredChunk
from app.db.keyword.base import KeywordIndex


class KeywordRetriever:
    """Searches a keyword index (BM25, Postgres full-text...) with the raw query."""

    def __init__(self, index: KeywordIndex):
        self.index = index

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return self.index.search(query, k)
