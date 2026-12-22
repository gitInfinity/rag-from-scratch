"""Request and response bodies for the query endpoint."""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    include_trace: bool = False


class Source(BaseModel):
    id: str
    score: float
    text: str


class TraceSpan(BaseModel):
    stage: str
    duration_ms: float
    outputs: str
    error: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    trace: list[TraceSpan] | None = None
