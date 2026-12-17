"""Three simulated providers with different behaviours. No network, no API key.

* ``fast``   - low constant latency, never fails.
* ``slow``   - high, variable latency; some calls time out (transient).
* ``strict`` - sliding-window rate limit; excess calls get a 429 (transient)
  with a ``retry_after`` hint.

All of them reject prompts containing ``[[invalid]]`` with a *permanent* error,
which gives tests and demos a deterministic way to trigger a non-retryable failure.

``time_scale`` shrinks every simulated duration (latency, timeout, window) by
the same factor, so benchmarks keep their *shape* while running faster.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import threading
import time
from abc import abstractmethod
from collections import deque

from ..errors import (
    InvalidRequestError,
    ProviderTimeoutError,
    RateLimitError,
    TransientError,
)
from ..models import LABELS, LLMRequest, TaskType
from .base import Provider

INVALID_MARKER = "[[invalid]]"


def render_reply(request: LLMRequest) -> str:
    """Deterministic fake model output for the request's task."""
    if request.task is TaskType.CLASSIFICATION:
        digest = int(hashlib.sha1(request.prompt.encode()).hexdigest()[:8], 16)
        return LABELS[digest % len(LABELS)]
    if request.task is TaskType.EXTRACTION:
        return json.dumps({name: f"value_of_{name}" for name in request.fields})
    return "Summary: " + " ".join(request.prompt.split()[-12:])


class SimulatedProvider(Provider):
    """Shared plumbing. Declared without ``name`` so it is not itself registered."""

    def __init__(self, *, time_scale: float = 1.0, seed: int | None = None) -> None:
        self._time_scale = time_scale
        self._rng = random.Random(seed)
        self._lock = threading.Lock()

    @abstractmethod
    def _plan(self, request: LLMRequest) -> tuple[float, TransientError | None]:
        """Decide how long this call takes and whether it fails (called under the lock)."""

    def _decide(self, request: LLMRequest) -> tuple[float, TransientError | None]:
        if INVALID_MARKER in request.prompt:
            raise InvalidRequestError(f"{type(self).__name__}: request rejected as malformed")
        with self._lock:
            return self._plan(request)

    def complete(self, request: LLMRequest) -> str:
        delay, error = self._decide(request)
        time.sleep(delay)
        if error is not None:
            raise error
        return render_reply(request)

    async def acomplete(self, request: LLMRequest) -> str:
        delay, error = self._decide(request)
        await asyncio.sleep(delay)
        if error is not None:
            raise error
        return render_reply(request)


class FastProvider(SimulatedProvider, name="fast"):
    """Fast and reliable: 20 ms, never fails."""

    def _plan(self, request: LLMRequest) -> tuple[float, TransientError | None]:
        return 0.02 * self._time_scale, None


class SlowFlakyProvider(SimulatedProvider, name="slow"):
    """Slow, latency uniformly 50-400 ms, ~12 % of calls end in a timeout after 600 ms."""

    def __init__(
        self, *, time_scale: float = 1.0, seed: int | None = None, timeout_rate: float = 0.12
    ) -> None:
        super().__init__(time_scale=time_scale, seed=seed)
        self._timeout_rate = timeout_rate

    def _plan(self, request: LLMRequest) -> tuple[float, TransientError | None]:
        if self._rng.random() < self._timeout_rate:
            return 0.6 * self._time_scale, ProviderTimeoutError("no reply within 0.6 s (simulated)")
        return self._rng.uniform(0.05, 0.4) * self._time_scale, None


class StrictRateLimitProvider(SimulatedProvider, name="strict"):
    """At most ``max_requests`` accepted per ``window`` seconds; the rest get a 429."""

    def __init__(
        self,
        *,
        time_scale: float = 1.0,
        seed: int | None = None,
        max_requests: int = 10,
        window: float = 1.0,
    ) -> None:
        super().__init__(time_scale=time_scale, seed=seed)
        self._max_requests = max_requests
        self._window = window * time_scale
        self._accepted: deque[float] = deque()

    def _plan(self, request: LLMRequest) -> tuple[float, TransientError | None]:
        now = time.monotonic()
        while self._accepted and now - self._accepted[0] >= self._window:
            self._accepted.popleft()
        if len(self._accepted) >= self._max_requests:
            wait = self._accepted[0] + self._window - now
            error = RateLimitError(
                f"rate limit: {self._max_requests} requests per {self._window:.3f}s (simulated)",
                retry_after=max(wait, 0.0),
            )
            return 0.005 * self._time_scale, error
        self._accepted.append(now)
        return 0.03 * self._time_scale, None
