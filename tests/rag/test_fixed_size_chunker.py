import pytest

from app.core.types import Document
from app.rag.chunking.fixed_size import FixedSizeChunker


def chunk(text: str, size: int, overlap: int) -> list:
    return FixedSizeChunker(size, overlap).chunk(Document(id="d", text=text, metadata={"source": "x"}))


def test_no_overlap_cuts_text_end_to_end():
    assert [c.text for c in chunk("abcdefghij", size=4, overlap=0)] == ["abcd", "efgh", "ij"]


def test_neighbours_share_the_overlap():
    chunks = chunk("abcdefghijklmnopqrst", size=10, overlap=3)
    assert all(a.text[-3:] == b.text[:3] for a, b in zip(chunks, chunks[1:], strict=False))


def test_ids_and_metadata():
    chunks = chunk("abcdefgh", size=4, overlap=0)
    assert [c.id for c in chunks] == ["d#0", "d#1"]
    assert all(c.document_id == "d" for c in chunks)
    assert [c.metadata for c in chunks] == [{"source": "x", "start": 0}, {"source": "x", "start": 4}]


def test_short_text_is_one_chunk():
    assert [c.text for c in chunk("hello", size=100, overlap=10)] == ["hello"]


def test_blank_windows_are_skipped():
    assert [c.text for c in chunk("abcd        efgh", size=4, overlap=0)] == ["abcd", "efgh"]
    assert chunk("", size=4, overlap=0) == []
    assert chunk(" \n ", size=4, overlap=0) == []


@pytest.mark.parametrize("overlap", [10, 11])
def test_overlap_must_be_smaller_than_size(overlap):
    with pytest.raises(ValueError, match="overlap must be smaller than size"):
        FixedSizeChunker(size=10, overlap=overlap)


@pytest.mark.parametrize(("length", "starts"), [(10, [0]), (11, [0, 7]), (17, [0, 7]), (18, [0, 7, 14])])
def test_last_chunk_always_adds_new_text(length, starts):
    chunks = chunk("x" * length, size=10, overlap=3)
    assert [c.metadata["start"] for c in chunks] == starts
    assert starts[-1] + len(chunks[-1].text) == length  # reaches the end of the text
