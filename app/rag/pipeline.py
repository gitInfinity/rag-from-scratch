"""Wires the stages together. It only knows the interfaces, so any stage can be swapped."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.tracing import Trace
from app.core.types import Answer
from app.db.keyword.base import KeywordIndex
from app.db.vectorstore.base import VectorStore
from app.rag.chunking.base import Chunker
from app.rag.embedding.base import Embedder
from app.rag.generation.base import Generator
from app.rag.generation.prompt import build_prompt
from app.rag.ingestion.base import Loader
from app.rag.reranking.base import Reranker
from app.rag.retrieval.base import Retriever


@dataclass
class IndexingPipeline:
    loader: Loader
    chunker: Chunker
    embedder: Embedder
    store: VectorStore
    keyword_index: KeywordIndex | None = None

    def run(self, source: str, trace: Trace | None = None) -> int:
        trace = trace or Trace()
        with trace.span("load", source) as s:
            documents = list(self.loader.load(source))
            s.outputs = [d.id for d in documents]
        with trace.span("chunk", len(documents)) as s:
            chunks = [c for d in documents for c in self.chunker.chunk(d)]
            s.outputs = len(chunks)
        with trace.span("embed", len(chunks)) as s:
            vectors = self.embedder.embed([c.text for c in chunks]) if chunks else []
            s.outputs = len(vectors)
        with trace.span("store", len(chunks)):
            if chunks:
                self.store.add(chunks, vectors)
        if self.keyword_index is not None:
            with trace.span("keyword_index", len(chunks)):
                if chunks:
                    self.keyword_index.add(chunks)
        return len(chunks)


@dataclass
class QueryPipeline:
    retriever: Retriever
    reranker: Reranker
    generator: Generator
    retrieve_k: int = 20
    top_n: int = 5

    def run(self, question: str, trace: Trace | None = None) -> Answer:
        trace = trace or Trace()
        with trace.span("retrieve", question) as s:
            candidates = self.retriever.retrieve(question, self.retrieve_k)
            s.outputs = [(c.chunk.id, c.score) for c in candidates]
        with trace.span("rerank", len(candidates)) as s:
            top = self.reranker.rerank(question, candidates, self.top_n)
            s.outputs = [(c.chunk.id, c.score) for c in top]
        with trace.span("prompt", len(top)) as s:
            prompt = build_prompt(question, top)
            s.outputs = prompt
        with trace.span("generate", len(prompt)) as s:
            text = self.generator.generate(prompt)
            s.outputs = text
        return Answer(text=text, sources=top)
