from app.core.types import Chunk, Document


class FixedSizeChunker:
    """Splits text into character windows with overlap. A simple baseline to compare others against."""

    def __init__(self, size: int = 1000, overlap: int = 200):
        if overlap >= size:
            raise ValueError("overlap must be smaller than size")
        self.size = size
        self.overlap = overlap

    def chunk(self, document: Document) -> list[Chunk]:
        step = self.size - self.overlap
        chunks = []
        # Stop once a window reaches the end, or the last chunk would only repeat the overlap.
        for i, start in enumerate(range(0, max(len(document.text) - self.overlap, 1), step)):
            text = document.text[start : start + self.size]
            if not text.strip():
                continue
            chunks.append(
                Chunk(
                    id=f"{document.id}#{i}",
                    document_id=document.id,
                    text=text,
                    metadata={**document.metadata, "start": start},
                )
            )
        return chunks
