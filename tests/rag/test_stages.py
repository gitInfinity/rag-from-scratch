"""The small stages, each tested on its own."""

import pytest

from app.core.types import Chunk, ScoredChunk
from app.rag.generation.prompt import build_prompt
from app.rag.ingestion.text_loader import TextFileLoader
from app.rag.reranking.passthrough import PassthroughReranker
from app.rag.retrieval.dense import DenseRetriever
from app.rag.retrieval.fusion import reciprocal_rank_fusion
from app.rag.retrieval.keyword import KeywordRetriever


def scored(text: str) -> ScoredChunk:
    return ScoredChunk(Chunk(id=text, document_id="d", text=text), score=1.0)


def test_prompt_numbers_the_sources_and_includes_the_question():
    prompt = build_prompt("Why?", [scored("first"), scored("second")])
    assert "[1] first\n\n[2] second" in prompt
    assert "Question: Why?" in prompt


def test_prompt_keeps_curly_braces_from_documents_and_questions():
    prompt = build_prompt("what is {x}?", [scored("code: {'a': 1}")])
    assert "{x}" in prompt and "{'a': 1}" in prompt


def test_prompt_accepts_a_custom_template():
    assert build_prompt("Q", [scored("C")], template="{question}|{context}") == "Q|[1] C"


def test_loader_reads_txt_and_md_in_subfolders_and_ignores_the_rest(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("café", encoding="utf-8")
    (tmp_path / "sub" / "b.md").write_text("# B", encoding="utf-8")
    (tmp_path / "c.py").write_text("ignored", encoding="utf-8")
    documents = list(TextFileLoader().load(str(tmp_path)))
    assert [d.text for d in documents] == ["café", "# B"]
    assert documents[0].id == documents[0].metadata["path"] == str(tmp_path / "a.txt")


def test_loader_reads_a_single_file(tmp_path):
    file = tmp_path / "a.txt"
    file.write_text("hello", encoding="utf-8")
    assert [d.text for d in TextFileLoader().load(str(file))] == ["hello"]


def test_passthrough_reranker_keeps_order_and_trims():
    candidates = [scored("a"), scored("b"), scored("c")]
    assert PassthroughReranker().rerank("q", candidates, top_n=2) == candidates[:2]


class RecordingBackend:
    """Acts as the embedder, vector store and keyword index, and records what it was asked."""

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return [[1.0, 2.0]]

    def search(self, query, k):
        self.calls.append((query, k))
        return [scored("hit")]


def test_dense_retriever_searches_with_the_embedded_query():
    backend = RecordingBackend()
    assert DenseRetriever(backend, backend).retrieve("hello", k=3) == [scored("hit")]
    assert backend.calls == [["hello"], ([1.0, 2.0], 3)]


def test_keyword_retriever_searches_with_the_raw_query():
    backend = RecordingBackend()
    assert KeywordRetriever(backend).retrieve("hello", k=3) == [scored("hit")]
    assert backend.calls == [("hello", 3)]


def test_fusion_scores_and_edge_cases():
    fused = reciprocal_rank_fusion([[scored("a")], [scored("b"), scored("a")]])
    assert fused[0].chunk.id == "a"
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert reciprocal_rank_fusion([]) == []
    with pytest.raises(ValueError, match="one weight per result list"):
        reciprocal_rank_fusion([[scored("a")]], weights=[1.0, 2.0])
