from app.core.types import ScoredChunk

DEFAULT_TEMPLATE = """Answer the question using only the context below.
If the context does not contain the answer, say you don't know.
Cite sources by their number, like [1].

Context:
{context}

Question: {question}
Answer:"""


def build_prompt(question: str, chunks: list[ScoredChunk], template: str = DEFAULT_TEMPLATE) -> str:
    context = "\n\n".join(f"[{i}] {sc.chunk.text}" for i, sc in enumerate(chunks, start=1))
    return template.format(context=context, question=question)
