from typing import Protocol


class Embedder(Protocol):
    """Turns texts into vectors. Implement one per model or provider."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...
