"""Wires the stages together. It only knows the interfaces, so any stage can be swapped.

Every stage runs inside stage(): it's timed, recorded in the trace and logged. If it fails,
the error is logged with its stack trace and re-raised as a RAGError naming the stage.
"""

import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from app.core.errors import RAGError
from app.core.tracing import Span, Trace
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

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 4000


@contextmanager
def stage(trace: Trace, name: str, inputs: Any) -> Iterator[Span]:
    try:
        with trace.span(name, inputs) as span:
            yield span
    except Exception as e:
        logger.exception("stage %s failed", name)
        raise RAGError(name, f"the {name} stage failed") from e
    logger.info("stage %s finished in %.1f ms", name, span.duration_ms)


def check_vectors(vectors: list[list[float]], expected: int) -> None:
    if len(vectors) != expected:
        raise ValueError(f"the embedder returned {len(vectors)} vectors for {expected} texts")
    if len({len(v) for v in vectors}) != 1 or not vectors[0]:
        raise ValueError("the embedder returned empty vectors or vectors of different lengths")
    if not all(math.isfinite(x) for v in vectors for x in v):
        raise ValueError("the embedder returned NaN or infinite values")


@dataclass
class IndexingReport:
    documents: int = 0
    chunks: int = 0
    failed_documents: dict[str, str] = field(default_factory=dict)  # document id -> error


@dataclass
class IndexingPipeline:
    loader: Loader
    chunker: Chunker
    embedder: Embedder
    store: VectorStore
    keyword_index: KeywordIndex | None = None

    def run(self, source: str, trace: Trace | None = None) -> IndexingReport:
        trace = trace or Trace()
        report = IndexingReport()

        with stage(trace, "load", source) as s:
            documents = list(self.loader.load(source))
            s.outputs = [d.id for d in documents]
        report.documents = len(documents)

        with stage(trace, "chunk", len(documents)) as s:
            chunks = []
            for doc in documents:
                try:
                    chunks.extend(self.chunker.chunk(doc))
                except Exception as e:  # one bad document shouldn't stop the rest
                    logger.exception("could not chunk %s, skipping it", doc.id)
                    report.failed_documents[doc.id] = repr(e)
            s.outputs = len(chunks)

        if not chunks:
            logger.warning("nothing to index in %s", source)
            return report

        with stage(trace, "embed", len(chunks)) as s:
            vectors = self.embedder.embed([c.text for c in chunks])
            check_vectors(vectors, len(chunks))
            s.outputs = len(vectors)

        with stage(trace, "store", len(chunks)):
            self.store.add(chunks, vectors)

        if self.keyword_index is not None:
            with stage(trace, "keyword_index", len(chunks)):
                self.keyword_index.add(chunks)

        report.chunks = len(chunks)
        logger.info(
            "indexed %s: %d documents, %d chunks, %d documents failed",
            source,
            report.documents,
            report.chunks,
            len(report.failed_documents),
        )
        return report


@dataclass
class QueryPipeline:
    retriever: Retriever
    reranker: Reranker
    generator: Generator
    retrieve_k: int = 20
    top_n: int = 5

    def run(self, question: str, trace: Trace | None = None) -> Answer:
        trace = trace or Trace()
        question = question.strip()
        if not 0 < len(question) <= MAX_QUESTION_CHARS:
            raise RAGError("input", f"the question must be 1 to {MAX_QUESTION_CHARS} characters", status_code=422)

        with stage(trace, "retrieve", question) as s:
            candidates = self.retriever.retrieve(question, self.retrieve_k)
            s.outputs = [(c.chunk.id, c.score) for c in candidates]
        if not candidates:
            logger.warning("retrieval found no chunks; the answer will have no sources")

        with stage(trace, "rerank", len(candidates)) as s:
            top = self.reranker.rerank(question, candidates, self.top_n)
            s.outputs = [(c.chunk.id, c.score) for c in top]

        with stage(trace, "prompt", len(top)) as s:
            prompt = build_prompt(question, top)
            s.outputs = prompt

        with stage(trace, "generate", len(prompt)) as s:
            text = self.generator.generate(prompt)
            if not text.strip():
                raise ValueError("the model returned an empty answer")
            s.outputs = text

        return Answer(text=text, sources=top)
