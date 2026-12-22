from collections.abc import Iterable
from pathlib import Path

from app.core.types import Document


class TextFileLoader:
    """Loads .txt and .md files from a file or a folder."""

    def __init__(self, extensions: tuple[str, ...] = (".txt", ".md")):
        self.extensions = extensions

    def load(self, source: str) -> Iterable[Document]:
        path = Path(source)
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.suffix in self.extensions)
        for f in files:
            yield Document(id=str(f), text=f.read_text(encoding="utf-8"), metadata={"path": str(f)})
