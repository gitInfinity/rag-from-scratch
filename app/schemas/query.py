"""Request and response bodies for the query endpoint."""

from pydantic import BaseModel


class QueryRequest(BaseModel):
    question: str
    include_trace: bool = False


class Source(BaseModel):
    id: str
    score: float
    text: str


class TraceSpan(BaseModel):
    stage: str
    duration_ms: float
    outputs: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    trace: list[TraceSpan] | None = None
