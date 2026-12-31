"""Semantic chunking: start a new chunk where the topic changes.

1. Split the text into sentences and embed each one.
2. Measure how different each sentence is from the one before it (cosine distance).
3. Start a new chunk at the biggest jumps, or when the chunk would pass max_chars.
"""

import re
from itertools import pairwise
from statistics import quantiles

from app.core.similarity import cosine
from app.core.types import Chunk, Document
from app.rag.embedding.base import Embedder

# A sentence ends after . ! or ? followed by a space, at a blank line, or at the end of the text.
SENTENCE = re.compile(r"\S.*?(?=(?<=[.!?])\s|\n\s*\n|\s*\Z)", re.DOTALL)


class SemanticChunker:
    def __init__(self, embedder: Embedder, percentile: int = 95, max_chars: int = 2000):
        """percentile: 95 splits at the biggest 5% of jumps in each document. Lower it for more, smaller chunks."""
        if not 1 <= percentile <= 99:
            raise ValueError("percentile must be between 1 and 99")
        if max_chars < 1:
            raise ValueError("max_chars must be at least 1")
        self.embedder = embedder
        self.percentile = percentile
        self.max_chars = max_chars

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.text
        # (start, end) of each sentence. One longer than max_chars is cut into pieces.
        spans = [
            (start, min(start + self.max_chars, match.end()))
            for match in SENTENCE.finditer(text)
            for start in range(match.start(), match.end(), self.max_chars)
        ]
        if not spans:
            return []

        vectors = self.embedder.embed([text[start:end] for start, end in spans])
        distances = [1 - cosine(a, b) for a, b in pairwise(vectors)]
        # One distance has nothing to be compared with, so two sentences stay together.
        threshold = (
            quantiles(distances, n=100, method="inclusive")[self.percentile - 1] if len(distances) > 1 else float("inf")
        )

        groups = [spans[0]]
        for (start, end), distance in zip(spans[1:], distances, strict=True):
            group_start = groups[-1][0]
            if distance > threshold or end - group_start > self.max_chars:
                groups.append((start, end))
            else:
                groups[-1] = (group_start, end)

        return [
            Chunk(
                id=f"{document.id}#{i}",
                document_id=document.id,
                text=text[start:end],
                metadata={**document.metadata, "start": start},
            )
            for i, (start, end) in enumerate(groups)
        ]
