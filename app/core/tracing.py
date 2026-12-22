"""Records what goes into and comes out of each stage, so every step is visible."""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Span:
    stage: str
    inputs: Any
    outputs: Any = None
    duration_ms: float = 0.0
    error: str | None = None


@dataclass
class Trace:
    spans: list[Span] = field(default_factory=list)

    @contextmanager
    def span(self, stage: str, inputs: Any) -> Generator[Span, None, None]:
        span = Span(stage=stage, inputs=inputs)
        start = time.perf_counter()
        try:
            yield span
        except Exception as e:
            span.error = f"{type(e).__name__}: {e}"
            raise
        finally:
            span.duration_ms = (time.perf_counter() - start) * 1000
            self.spans.append(span)
