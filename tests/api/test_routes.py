from fastapi.testclient import TestClient

from app.core.types import Chunk
from app.db.vectorstore.in_memory import InMemoryVectorStore
from app.main import create_app
from app.rag.pipeline import QueryPipeline
from app.rag.reranking.passthrough import PassthroughReranker
from app.rag.retrieval.dense import DenseRetriever
from tests.fakes import BagOfLettersEmbedder, EchoGenerator


def make_client() -> TestClient:
    embedder, store = BagOfLettersEmbedder(), InMemoryVectorStore()
    chunk = Chunk(id="c1", document_id="d1", text="Paris is the capital of France.")
    store.add([chunk], embedder.embed([chunk.text]))
    pipeline = QueryPipeline(DenseRetriever(embedder, store), PassthroughReranker(), EchoGenerator(), top_n=1)
    return TestClient(create_app(pipeline, setup_logging=False))


def test_health():
    assert make_client().get("/health").json() == {"status": "ok"}


def test_query_with_trace():
    body = make_client().post("/query", json={"question": "capital of France?", "include_trace": True}).json()
    assert body["answer"] == "stub answer"
    assert body["sources"][0]["id"] == "c1"
    assert [s["stage"] for s in body["trace"]] == ["retrieve", "rerank", "prompt", "generate"]


def test_trace_is_left_out_by_default():
    assert make_client().post("/query", json={"question": "capital of France?"}).json()["trace"] is None
