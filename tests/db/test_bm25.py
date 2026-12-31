from app.core.types import Chunk
from app.db.keyword.bm25 import BM25Index


def make_chunk(cid: str, text: str) -> Chunk:
    return Chunk(id=cid, document_id="d", text=text)


def test_ranks_exact_term_match_first():
    index = BM25Index()
    index.add(
        [
            make_chunk("a", "The streaming API sends server-sent events."),
            make_chunk("b", "Prompt caching lowers cost for repeated prefixes."),
            make_chunk("c", "Error code 529 means the API is overloaded."),
        ]
    )
    results = index.search("what does error 529 mean", k=3)
    assert results[0].chunk.id == "c"
    assert all(r.chunk.id != "b" for r in results)  # shares no words with the query


def test_rare_terms_weigh_more_than_common_ones():
    index = BM25Index()
    index.add([make_chunk("a", "api api api overloaded"), make_chunk("b", "api"), make_chunk("c", "api")])
    assert index.search("overloaded", k=1)[0].chunk.id == "a"
    assert index.idf("overloaded") > index.idf("api")


def test_re_adding_a_chunk_replaces_it():
    index = BM25Index()
    index.add([make_chunk("a", "old words")])
    index.add([make_chunk("a", "new words")])
    assert index.search("old", k=5) == []
    assert index.search("new", k=5)[0].chunk.text == "new words"


def test_empty_index_returns_nothing():
    assert BM25Index().search("anything", k=5) == []


def test_chunks_without_any_words_do_not_crash_search():
    index = BM25Index()
    index.add([make_chunk("a", "---")])
    assert index.search("anything", k=5) == []
