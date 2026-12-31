import pytest

from app.core.types import Chunk
from app.db.vectorstore.in_memory import InMemoryVectorStore

A, B = (Chunk(id=i, document_id="d", text=i) for i in "ab")


def test_returns_the_closest_chunks_first_and_at_most_k():
    store = InMemoryVectorStore()
    store.add([A, B], [[1.0, 0.0], [0.0, 1.0]])
    results = store.search([0.1, 0.9], k=5)
    assert [r.chunk.id for r in results] == ["b", "a"]
    assert results[0].score > results[1].score
    assert len(store.search([0.1, 0.9], k=1)) == 1


def test_empty_store_returns_nothing():
    assert InMemoryVectorStore().search([1.0], k=5) == []


def test_rejects_mismatched_input():
    store = InMemoryVectorStore()
    with pytest.raises(ValueError, match="same length"):
        store.add([A, B], [[1.0]])
    store.add([A], [[1.0, 0.0]])
    with pytest.raises(ValueError):  # query vector of a different length
        store.search([1.0], k=1)
