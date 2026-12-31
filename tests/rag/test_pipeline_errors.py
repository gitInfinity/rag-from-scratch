import logging
import math

import pytest

from app.core.errors import RAGError
from app.core.tracing import Trace
from app.core.types import Chunk
from app.db.keyword.bm25 import BM25Index
from app.db.vectorstore.in_memory import InMemoryVectorStore
from app.rag.chunking.fixed_size import FixedSizeChunker
from app.rag.ingestion.text_loader import TextFileLoader
from app.rag.pipeline import IndexingPipeline, QueryPipeline
from app.rag.reranking.passthrough import PassthroughReranker
from app.rag.retrieval.dense import DenseRetriever
from app.rag.retrieval.hybrid import HybridRetriever
from app.rag.retrieval.keyword import KeywordRetriever
from tests.fakes import BagOfLettersEmbedder, EchoGenerator


class FixedEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, texts):
        return self.vectors


class FailingEmbedder:
    def embed(self, texts):
        raise TimeoutError("slow")


class FailingRetriever:
    def retrieve(self, query, k):
        raise ConnectionError("database down")


class BlankGenerator:
    def generate(self, prompt):
        return "   "


class PickyChunker:
    """Fails on any document containing the word 'bad'."""

    def chunk(self, document):
        if "bad" in document.text:
            raise RuntimeError("cannot parse")
        return FixedSizeChunker(100, 10).chunk(document)


def write(tmp_path, **files):
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    return str(tmp_path)


def indexing(embedder=None, chunker=None):
    return IndexingPipeline(
        TextFileLoader(),
        chunker or FixedSizeChunker(100, 10),
        embedder or BagOfLettersEmbedder(),
        InMemoryVectorStore(),
    )


def test_missing_source_fails_in_load_stage():
    with pytest.raises(RAGError) as error:
        indexing().run("does/not/exist")
    assert error.value.stage == "load"
    assert isinstance(error.value.__cause__, FileNotFoundError)


def test_unreadable_and_empty_files_are_skipped_with_a_warning(tmp_path, caplog):
    write(tmp_path, **{"good.txt": "hello there", "empty.txt": "  "})
    (tmp_path / "binary.txt").write_bytes(b"\xff\xfe\x00")
    with caplog.at_level(logging.WARNING, logger="app"):
        report = indexing().run(str(tmp_path))
    assert report.documents == 1
    assert "skipping unreadable file" in caplog.text and "skipping empty file" in caplog.text


def test_document_that_fails_to_chunk_is_skipped_and_reported(tmp_path):
    source = write(tmp_path, **{"a.txt": "fine text", "b.txt": "bad text"})
    report = indexing(chunker=PickyChunker()).run(source)
    assert report.chunks == 1
    assert "cannot parse" in report.failed_documents[str(tmp_path / "b.txt")]


@pytest.mark.parametrize(
    ("vectors", "problem"),
    [
        ([[1.0, 0.0]], "returned 1 vectors for 2 texts"),
        ([[1.0, 0.0], [1.0]], "different lengths"),
        ([[], []], "empty vectors"),
        ([[1.0, math.nan], [1.0, 0.0]], "NaN"),
    ],
)
def test_bad_embedder_output_is_caught(tmp_path, vectors, problem):
    source = write(tmp_path, **{"a.txt": "one", "b.txt": "two"})
    with pytest.raises(RAGError) as error:
        indexing(embedder=FixedEmbedder(vectors)).run(source)
    assert error.value.stage == "embed"
    assert problem in str(error.value.__cause__)


def test_failed_stage_is_logged_and_recorded_in_the_trace(tmp_path, caplog):
    source = write(tmp_path, **{"a.txt": "one"})
    trace = Trace()
    with caplog.at_level(logging.ERROR, logger="app"), pytest.raises(RAGError):
        indexing(embedder=FailingEmbedder()).run(source, trace)
    assert trace.spans[-1].stage == "embed" and "TimeoutError" in trace.spans[-1].error
    assert "stage embed failed" in caplog.text


def query_pipeline(retriever=None, generator=None):
    embedder, store = BagOfLettersEmbedder(), InMemoryVectorStore()
    chunk = Chunk(id="c1", document_id="d", text="Paris is the capital of France")
    store.add([chunk], embedder.embed([chunk.text]))
    retriever = retriever or DenseRetriever(embedder, store)
    return QueryPipeline(retriever, PassthroughReranker(), generator or EchoGenerator(), top_n=1)


@pytest.mark.parametrize("question", ["", "   ", "x" * 4001])
def test_bad_questions_are_rejected(question):
    with pytest.raises(RAGError) as error:
        query_pipeline().run(question)
    assert error.value.stage == "input" and error.value.status_code == 422


def test_retriever_failure_names_the_stage():
    with pytest.raises(RAGError) as error:
        query_pipeline(retriever=FailingRetriever()).run("capital?")
    assert error.value.stage == "retrieve"
    assert isinstance(error.value.__cause__, ConnectionError)


def test_blank_answer_is_an_error():
    with pytest.raises(RAGError) as error:
        query_pipeline(generator=BlankGenerator()).run("capital?")
    assert error.value.stage == "generate"


def test_hybrid_keeps_working_when_one_retriever_fails(caplog):
    index = BM25Index()
    index.add([Chunk(id="c1", document_id="d", text="Paris is the capital of France")])
    hybrid = HybridRetriever([FailingRetriever(), KeywordRetriever(index)])
    with caplog.at_level(logging.ERROR, logger="app"):
        results = hybrid.retrieve("capital of France", k=5)
    assert [r.chunk.id for r in results] == ["c1"]
    assert "FailingRetriever failed, continuing without it" in caplog.text


def test_hybrid_fails_when_every_retriever_fails():
    with pytest.raises(RuntimeError, match="every retriever failed"):
        HybridRetriever([FailingRetriever(), FailingRetriever()]).retrieve("q", k=5)


def test_source_with_nothing_to_index_is_not_an_error(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="app"):
        report = indexing().run(str(tmp_path))
    assert report.documents == report.chunks == 0
    assert "nothing to index" in caplog.text


def test_no_results_still_answers_without_sources(caplog):
    empty = DenseRetriever(BagOfLettersEmbedder(), InMemoryVectorStore())
    with caplog.at_level(logging.WARNING, logger="app"):
        answer = query_pipeline(retriever=empty).run("capital?")
    assert answer.sources == []
    assert "retrieval found no chunks" in caplog.text
