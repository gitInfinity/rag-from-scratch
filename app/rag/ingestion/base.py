from typing import Iterable, Protocol

from app.core.types import Document


class Loader(Protocol):
    """Turns a source (file, folder, URL...) into Documents."""

    def load(self, source: str) -> Iterable[Document]: ...
