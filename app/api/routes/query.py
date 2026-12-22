from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.deps import get_query_pipeline
from app.core.tracing import Trace
from app.rag.pipeline import QueryPipeline
from app.schemas.query import QueryRequest, QueryResponse, Source, TraceSpan

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
def query(
    req: QueryRequest,
    pipeline: Annotated[QueryPipeline, Depends(get_query_pipeline)],
) -> QueryResponse:
    trace = Trace()
    answer = pipeline.run(req.question, trace)
    return QueryResponse(
        answer=answer.text,
        sources=[Source(id=s.chunk.id, score=s.score, text=s.chunk.text) for s in answer.sources],
        trace=[
            TraceSpan(
                stage=sp.stage, duration_ms=round(sp.duration_ms, 2), outputs=repr(sp.outputs)[:500], error=sp.error
            )
            for sp in trace.spans
        ]
        if req.include_trace
        else None,
    )
