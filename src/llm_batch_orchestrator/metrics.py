"""Thread-safe collector of execution metrics."""

from __future__ import annotations

import contextlib
import statistics
import threading
import time
from collections.abc import Iterator

from .models import MetricsSnapshot


def _percentile(sorted_values: list[float], q: float) -> float:
    """Nearest-rank percentile of an already sorted list (0.0 when empty)."""
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, round(q * (len(sorted_values) - 1))))
    return sorted_values[index]


class Metrics:
    """Mutable counters updated by the handler, frozen into a snapshot at the end.

    A single lock guards everything: it is held for a few microseconds per
    update, negligible compared with a network call, and it makes the same
    class safe for both the asyncio and the threading strategy.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._call_latencies: list[float] = []  # one entry per provider call (ok or not)
        self._succeeded = 0
        self._failed = 0
        self._retries = 0
        self._attempts = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._in_flight = 0
        self._peak = 0
        self._started = time.perf_counter()
        self._ended: float | None = None

    def record_attempt(self, elapsed: float) -> None:
        """Record one provider call (an original try or a retry) and its duration."""
        with self._lock:
            self._attempts += 1
            self._call_latencies.append(elapsed)

    def record_retry(self) -> None:
        """Count one retry."""
        with self._lock:
            self._retries += 1

    def record_success(self, prompt_tokens: int, completion_tokens: int) -> None:
        """Count a successful request with its estimated tokens."""
        with self._lock:
            self._succeeded += 1
            self._prompt_tokens += prompt_tokens
            self._completion_tokens += completion_tokens

    def record_failure(self) -> None:
        """Count a failed request."""
        with self._lock:
            self._failed += 1

    @contextlib.contextmanager
    def in_flight(self) -> Iterator[None]:
        """Track how many provider calls run at the same time (and the peak)."""
        with self._lock:
            self._in_flight += 1
            self._peak = max(self._peak, self._in_flight)
        try:
            yield
        finally:
            with self._lock:
                self._in_flight -= 1

    def stop(self) -> None:
        """Freeze the wall-clock timer."""
        self._ended = time.perf_counter()

    def snapshot(self) -> MetricsSnapshot:
        """Immutable copy of the current values."""
        with self._lock:
            ordered = sorted(self._call_latencies)
            end = self._ended if self._ended is not None else time.perf_counter()
            return MetricsSnapshot(
                succeeded=self._succeeded,
                failed=self._failed,
                retries=self._retries,
                attempts=self._attempts,
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens,
                wall_time_s=end - self._started,
                latency_mean_s=statistics.fmean(ordered) if ordered else 0.0,
                latency_p50_s=_percentile(ordered, 0.50),
                latency_p95_s=_percentile(ordered, 0.95),
                peak_in_flight=self._peak,
            )
