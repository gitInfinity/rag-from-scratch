from typing import Protocol

from app.core.types import Chunk, Document


class Chunker(Protocol):
    """Splits one Document into Chunks."""

    def chunk(self, document: Document) -> list[Chunk]: ...
