import pytest

from app.core.similarity import cosine
from app.core.tracing import Trace


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1.0, 2.0], [2.0, 4.0], 1.0),  # same direction, different length
        ([1.0, 0.0], [0.0, 1.0], 0.0),
        ([1.0, 0.0], [-1.0, 0.0], -1.0),
        ([0.0, 0.0], [1.0, 0.0], 0.0),  # a zero vector has no direction
    ],
)
def test_cosine(a, b, expected):
    assert cosine(a, b) == pytest.approx(expected)


def test_cosine_rejects_different_lengths():
    with pytest.raises(ValueError):
        cosine([1.0], [1.0, 2.0])


def test_trace_records_spans_in_order_including_failures():
    trace = Trace()
    with trace.span("load", "in") as span:
        span.outputs = "out"
    with pytest.raises(KeyError), trace.span("embed", 1):
        raise KeyError("x")
    load, embed = trace.spans
    assert (load.stage, load.inputs, load.outputs, load.error) == ("load", "in", "out", None)
    assert load.duration_ms >= 0
    assert (embed.stage, embed.error) == ("embed", "KeyError: 'x'")
