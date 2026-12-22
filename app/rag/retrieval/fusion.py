"""Ways to merge several ranked result lists into one."""

from app.core.types import Chunk, ScoredChunk


def reciprocal_rank_fusion(
    result_lists: list[list[ScoredChunk]],
    weights: list[float] | None = None,
    k: int = 60,
) -> list[ScoredChunk]:
    """Each chunk scores sum(weight / (k + rank)) over the lists it appears in.

    Only ranks are used, so scores on different scales (cosine, BM25) can be mixed safely.
    """
    weights = weights or [1.0] * len(result_lists)
    if len(weights) != len(result_lists):
        raise ValueError("need one weight per result list")
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for results, weight in zip(result_lists, weights, strict=True):
        for rank, scored in enumerate(results, start=1):
            cid = scored.chunk.id
            chunks.setdefault(cid, scored.chunk)
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [ScoredChunk(chunk=chunks[cid], score=s) for cid, s in ranked]
