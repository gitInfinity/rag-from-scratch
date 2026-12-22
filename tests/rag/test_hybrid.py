from app.core.types import Chunk, ScoredChunk
from app.rag.retrieval.fusion import reciprocal_rank_fusion
from app.rag.retrieval.hybrid import HybridRetriever


def sc(cid: str, score: float = 0.0) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(id=cid, document_id="d", text=cid), score=score)


class FixedRetriever:
    def __init__(self, ids: list[str]):
        self.ids = ids
        self.asked_k: int | None = None

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.asked_k = k
        return [sc(i) for i in self.ids[:k]]


def test_rrf_rewards_chunks_found_by_both_lists():
    dense = [sc("a", 0.9), sc("b", 0.8), sc("c", 0.7)]
    keyword = [sc("c", 12.0), sc("d", 9.0), sc("a", 3.0)]
    fused = reciprocal_rank_fusion([dense, keyword])
    assert [s.chunk.id for s in fused[:2]] == ["a", "c"]
    assert {s.chunk.id for s in fused} == {"a", "b", "c", "d"}


def test_rrf_weights_shift_the_order():
    fused = reciprocal_rank_fusion([[sc("a")], [sc("b")]], weights=[1.0, 2.0])
    assert fused[0].chunk.id == "b"


def test_hybrid_merges_and_trims_to_k():
    semantic, keyword = FixedRetriever(["a", "b", "c"]), FixedRetriever(["c", "d"])
    results = HybridRetriever([semantic, keyword], candidates_per_retriever=10).retrieve("q", k=2)
    assert len(results) == 2
    assert results[0].chunk.id == "c"  # the only chunk both retrievers found
    assert semantic.asked_k == keyword.asked_k == 10
