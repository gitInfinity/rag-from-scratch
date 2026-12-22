"""BM25 keyword search written from scratch, kept in memory."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable

from app.core.types import Chunk, ScoredChunk

_TOKEN = re.compile(r"\w+")


def simple_tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """Okapi BM25. k1 controls how fast repeated words stop adding score; b controls length normalisation."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, tokenize: Callable[[str], list[str]] = simple_tokenize):
        self.k1 = k1
        self.b = b
        self.tokenize = tokenize
        self._chunks: dict[str, Chunk] = {}
        self._term_freqs: dict[str, Counter[str]] = {}
        self._lengths: dict[str, int] = {}
        self._postings: dict[str, set[str]] = defaultdict(set)  # term -> chunk ids containing it

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            if chunk.id in self._chunks:
                self._remove(chunk.id)
            tokens = self.tokenize(chunk.text)
            tf = Counter(tokens)
            self._chunks[chunk.id] = chunk
            self._term_freqs[chunk.id] = tf
            self._lengths[chunk.id] = len(tokens)
            for term in tf:
                self._postings[term].add(chunk.id)

    def _remove(self, chunk_id: str) -> None:
        for term in self._term_freqs.pop(chunk_id):
            self._postings[term].discard(chunk_id)
        del self._chunks[chunk_id]
        del self._lengths[chunk_id]

    def _idf(self, term: str) -> float:
        n, df = len(self._chunks), len(self._postings.get(term, ()))
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        if not self._chunks:
            return []
        avg_len = sum(self._lengths.values()) / len(self._lengths)
        scores: dict[str, float] = defaultdict(float)
        for term in set(self.tokenize(query)):
            idf = self._idf(term)
            for chunk_id in self._postings.get(term, ()):
                tf = self._term_freqs[chunk_id][term]
                norm = 1 - self.b + self.b * self._lengths[chunk_id] / avg_len
                scores[chunk_id] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
        return [ScoredChunk(chunk=self._chunks[cid], score=s) for cid, s in ranked]
