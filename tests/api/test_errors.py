from fastapi.testclient import TestClient

from app.main import create_app
from app.rag.pipeline import QueryPipeline
from app.rag.reranking.passthrough import PassthroughReranker
from tests.fakes import EchoGenerator


class FailingRetriever:
    def retrieve(self, query, k):
        raise ConnectionError("secret internal detail")


def make_client() -> TestClient:
    pipeline = QueryPipeline(FailingRetriever(), PassthroughReranker(), EchoGenerator())
    return TestClient(create_app(pipeline, setup_logging=False))


def test_stage_failure_returns_clean_json_without_internal_details():
    response = make_client().post("/query", json={"question": "hi"})
    assert response.status_code == 500
    assert response.json() == {
        "error": {
            "stage": "retrieve",
            "message": "the retrieve stage failed",
            "request_id": response.headers["X-Request-ID"],
        }
    }
    assert "secret internal detail" not in response.text


def test_request_id_is_reused_or_generated():
    client = make_client()
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"
    assert len(client.get("/health").headers["X-Request-ID"]) == 32


def test_empty_question_is_rejected():
    assert make_client().post("/query", json={"question": ""}).status_code == 422


def test_unexpected_error_returns_clean_json():
    class BrokenPipeline:
        def run(self, question, trace):
            raise RuntimeError("secret internal detail")

    response = TestClient(create_app(BrokenPipeline(), setup_logging=False)).post("/query", json={"question": "hi"})
    assert response.status_code == 500
    assert response.json()["error"]["stage"] == "unknown"
    assert response.json()["error"]["request_id"] == response.headers["X-Request-ID"]
    assert "secret internal detail" not in response.text


def test_blank_question_passes_validation_but_is_rejected_by_the_pipeline():
    response = make_client().post("/query", json={"question": "   "})
    assert response.status_code == 422
    assert response.json()["error"]["stage"] == "input"
