"""BM25 keyword search written from scratch, kept in memory."""

import math
import re
from collections import Counter

from app.core.types import Chunk, ScoredChunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25Index:
    """Okapi BM25: scores chunks by how often they contain the query's words.

    Rare words count more (idf). k1 limits how much repeating a word helps.
    b controls how much long chunks are penalised.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: dict[str, Chunk] = {}
        self.word_counts: dict[str, Counter[str]] = {}  # chunk id -> how often each word appears
        self.doc_freq: Counter[str] = Counter()  # word -> how many chunks contain it

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            if chunk.id in self.word_counts:  # re-adding a chunk replaces it
                self.doc_freq.subtract(self.word_counts[chunk.id].keys())
            counts = Counter(tokenize(chunk.text))
            self.chunks[chunk.id] = chunk
            self.word_counts[chunk.id] = counts
            self.doc_freq.update(counts.keys())

    def idf(self, word: str) -> float:
        n, df = len(self.chunks), self.doc_freq[word]
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        if not self.chunks:
            return []
        # "or 1": when no chunk has any words, the average is 0 and can't be divided by.
        avg_length = sum(c.total() for c in self.word_counts.values()) / len(self.chunks) or 1
        words = set(tokenize(query))
        results = []
        for chunk_id, counts in self.word_counts.items():
            length_factor = 1 - self.b + self.b * counts.total() / avg_length
            score = sum(
                self.idf(w) * counts[w] * (self.k1 + 1) / (counts[w] + self.k1 * length_factor)
                for w in words
                if counts[w]
            )
            if score > 0:
                results.append(ScoredChunk(self.chunks[chunk_id], score))
        return sorted(results, key=lambda r: r.score, reverse=True)[:k]
