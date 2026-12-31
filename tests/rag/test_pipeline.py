from app.core.tracing import Trace
from app.db.keyword.bm25 import BM25Index
from app.db.vectorstore.in_memory import InMemoryVectorStore
from app.rag.chunking.fixed_size import FixedSizeChunker
from app.rag.ingestion.text_loader import TextFileLoader
from app.rag.pipeline import IndexingPipeline, QueryPipeline
from app.rag.reranking.passthrough import PassthroughReranker
from app.rag.retrieval.dense import DenseRetriever
from tests.fakes import BagOfLettersEmbedder, EchoGenerator


def test_end_to_end(tmp_path):
    (tmp_path / "a.txt").write_text("Paris is the capital of France.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Bananas are yellow fruit.", encoding="utf-8")

    embedder, store, generator = BagOfLettersEmbedder(), InMemoryVectorStore(), EchoGenerator()
    report = IndexingPipeline(TextFileLoader(), FixedSizeChunker(size=100, overlap=10), embedder, store).run(
        str(tmp_path)
    )
    assert report.chunks == 2 and report.documents == 2

    trace = Trace()
    answer = QueryPipeline(DenseRetriever(embedder, store), PassthroughReranker(), generator, top_n=1).run(
        "What is the capital of France?", trace
    )
    assert answer.text == "stub answer"
    assert len(answer.sources) == 1
    assert "[1]" in generator.last_prompt
    assert [s.stage for s in trace.spans] == ["retrieve", "rerank", "prompt", "generate"]


def test_indexing_also_fills_the_keyword_index(tmp_path):
    (tmp_path / "a.txt").write_text("Paris is the capital of France.", encoding="utf-8")
    index, trace = BM25Index(), Trace()
    IndexingPipeline(
        TextFileLoader(), FixedSizeChunker(100, 10), BagOfLettersEmbedder(), InMemoryVectorStore(), index
    ).run(str(tmp_path), trace)
    assert index.search("paris", k=1)[0].chunk.text == "Paris is the capital of France."
    assert [s.stage for s in trace.spans] == ["load", "chunk", "embed", "store", "keyword_index"]


def test_chunker_overlap():
    from app.core.types import Document

    chunks = FixedSizeChunker(size=10, overlap=5).chunk(Document(id="d", text="abcdefghijklmnopqrst"))
    assert [c.text for c in chunks] == ["abcdefghij", "fghijklmno", "klmnopqrst"]
