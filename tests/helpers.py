"""Shared test doubles. Every provider call in the engine tests goes through a ``Mock``."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from unittest import mock

from llm_batch_orchestrator.models import EngineConfig, LLMRequest, TaskType
from llm_batch_orchestrator.providers.base import Provider
from llm_batch_orchestrator.providers.simulated import render_reply

FAST_CONFIG = dict(base_delay=0.0, max_delay=0.0, jitter=False)


def config(**overrides: object) -> EngineConfig:
    """EngineConfig with zero backoff so retry tests do not sleep."""
    return EngineConfig(**{**FAST_CONFIG, **overrides})  # type: ignore[arg-type]


def summary_requests(count: int, provider: str = "mock") -> list[LLMRequest]:
    """``count`` summary requests with ids r0..r{count-1}."""
    return [
        LLMRequest(id=f"r{i}", provider=provider, task=TaskType.SUMMARY, prompt=f"document {i}")
        for i in range(count)
    ]


def make_provider(
    reply: Callable[[LLMRequest], str] = render_reply,
    *,
    delay: Callable[[LLMRequest], float] = lambda r: 0.0,
    before: Callable[[LLMRequest], None] | None = None,
) -> mock.Mock:
    """A ``Mock(spec=Provider)`` whose sync and async calls share the same behaviour.

    ``before`` runs at the start of every call (use it to raise errors);
    ``delay`` simulates latency per request.
    """
    provider = mock.Mock(spec=Provider)

    def sync_call(request: LLMRequest) -> str:
        if before:
            before(request)
        time.sleep(delay(request))
        return reply(request)

    async def async_call(request: LLMRequest) -> str:
        if before:
            before(request)
        await asyncio.sleep(delay(request))
        return reply(request)

    provider.complete.side_effect = sync_call
    provider.acomplete.side_effect = async_call
    return provider


class ConcurrencyProbe:
    """Counts simultaneous in-flight calls (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0

    def enter(self) -> None:
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)

    def exit(self) -> None:
        with self._lock:
            self.active -= 1
