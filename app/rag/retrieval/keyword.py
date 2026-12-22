from app.core.types import ScoredChunk
from app.db.keyword.base import KeywordIndex


class KeywordRetriever:
    """Keyword search: looks the raw query up in a keyword index (BM25, Postgres full-text...)."""

    def __init__(self, index: KeywordIndex):
        self.index = index

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return self.index.search(query, k)
