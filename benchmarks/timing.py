"""High-resolution timing utilities using time.perf_counter_ns()."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class PipelineTimer:
    """Named-mark timer for decomposing pipeline latency."""

    _marks: dict[str, int] = field(default_factory=dict)

    def mark(self, name: str) -> None:
        """Record a named timestamp (nanoseconds)."""
        self._marks[name] = time.perf_counter_ns()

    def elapsed_ms(self, start: str, end: str) -> float:
        """Compute elapsed time between two marks in milliseconds."""
        return (self._marks[end] - self._marks[start]) / 1_000_000

    def elapsed_ns(self, start: str, end: str) -> int:
        return self._marks[end] - self._marks[start]

    def get(self, name: str) -> int:
        return self._marks[name]
