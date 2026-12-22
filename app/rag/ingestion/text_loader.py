import logging
from collections.abc import Iterator
from pathlib import Path

from app.core.types import Document

logger = logging.getLogger(__name__)


class TextFileLoader:
    """Loads .txt and .md files from a file or a folder. Unreadable or empty files are logged and skipped."""

    def __init__(self, extensions: tuple[str, ...] = (".txt", ".md")):
        self.extensions = extensions

    def load(self, source: str) -> Iterator[Document]:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"source not found: {source}")
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.suffix in self.extensions)
        for file in files:
            try:
                text = file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as e:
                logger.warning("skipping unreadable file %s: %s", file, e)
                continue
            if not text.strip():
                logger.warning("skipping empty file %s", file)
                continue
            yield Document(id=str(file), text=text, metadata={"path": str(file)})
