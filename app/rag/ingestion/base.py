from collections.abc import Iterable
from typing import Protocol

from app.core.types import Document


class Loader(Protocol):
    """Turns a source (file, folder, URL...) into Documents."""

    def load(self, source: str) -> Iterable[Document]: ...
