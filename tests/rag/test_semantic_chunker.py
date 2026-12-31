import pytest

from app.core.types import Document
from app.rag.chunking.semantic import SemanticChunker


class TopicEmbedder:
    """Sentences about cats point one way, everything else points another."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if "cat" in t.lower() else [0.0, 1.0] for t in texts]


def chunk(text: str, **options) -> list:
    return SemanticChunker(TopicEmbedder(), **options).chunk(Document(id="d", text=text, metadata={"source": "x"}))


def test_splits_where_the_topic_changes():
    text = "Cats purr. A cat naps.\nCats hunt mice. Rust is fast. Rust has no GC."
    chunks = chunk(text)
    assert [c.text for c in chunks] == ["Cats purr. A cat naps.\nCats hunt mice.", "Rust is fast. Rust has no GC."]
    assert [c.id for c in chunks] == ["d#0", "d#1"]
    assert [c.metadata for c in chunks] == [{"source": "x", "start": 0}, {"source": "x", "start": text.index("Rust")}]


def test_one_topic_stays_in_one_chunk():
    assert len(chunk("Cats purr. A cat naps. Cats hunt mice.")) == 1


def test_blank_line_ends_a_sentence_without_punctuation():
    chunks = chunk("About cats\n\nCats purr.\n\nAbout Rust\n\nRust is fast.")
    assert [c.text for c in chunks] == ["About cats\n\nCats purr.", "About Rust\n\nRust is fast."]


def test_chunks_never_exceed_max_chars():
    text = "Cats purr. " * 10 + "cat" * 50
    chunks = chunk(text, max_chars=40)
    assert all(len(c.text) <= 40 for c in chunks)
    assert "".join("".join(c.text for c in chunks).split()) == "".join(text.split())  # nothing lost


def test_empty_and_single_sentence_documents():
    assert chunk(" \n\n ") == []
    assert [c.text for c in chunk("Cats purr.")] == ["Cats purr."]


def test_rejects_bad_percentile():
    with pytest.raises(ValueError, match="percentile"):
        chunk("Cats purr.", percentile=100)
