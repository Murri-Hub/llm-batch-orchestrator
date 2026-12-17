"""Interchangeable concurrency strategies.

All of them take the same inputs and return ``{request_id: outcome}``; the
:class:`~llm_batch_orchestrator.engine.Orchestrator` then restores input order.
The concurrency ceiling is enforced by a semaphore inside the handler, never by
``sleep`` calls.
"""

from __future__ import annotations

import asyncio
import concurrent.futures as cf
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Coroutine, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

from .models import FailureRecord, LLMRequest, LLMResponse
from .registry import AutoRegister

if TYPE_CHECKING:
    from .engine import Handler

_LOG = logging.getLogger(__name__)
Outcomes = dict[str, "LLMResponse | FailureRecord"]
T = TypeVar("T")
DEADLINE_REASON = "batch deadline reached before this request completed"


class Strategy(AutoRegister, ABC):
    """How a batch is executed. Subclass with ``name=...`` to register a new one."""

    _registry: ClassVar[dict[str, type[Strategy]]] = {}

    @abstractmethod
    def run(
        self, requests: Sequence[LLMRequest], handler: Handler, deadline: float | None
    ) -> Outcomes:
        """Execute every request; ``deadline`` is a max duration in seconds (or ``None``)."""


class SequentialStrategy(Strategy, name="sequential"):
    """Baseline: one request at a time, like the original nightly script."""

    def run(
        self, requests: Sequence[LLMRequest], handler: Handler, deadline: float | None
    ) -> Outcomes:
        end = None if deadline is None else time.monotonic() + deadline
        outcomes: Outcomes = {}
        for request in requests:
            if end is not None and time.monotonic() >= end:
                outcomes[request.id] = handler.cancelled(request, DEADLINE_REASON)
            else:
                outcomes[request.id] = handler.handle_sync(request)
        return outcomes


def _run_coroutine(coro: Coroutine[Any, Any, T]) -> T:
    """``asyncio.run`` that also works when a loop is already running (Jupyter / Colab)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with cf.ThreadPoolExecutor(max_workers=1) as pool:  # fresh loop in a helper thread
        return pool.submit(asyncio.run, coro).result()


class AsyncioStrategy(Strategy, name="asyncio"):
    """Main strategy: one coroutine per request, results collected as they complete.

    All tasks are created up front; each one waits on the semaphore, so at most
    ``max_concurrency`` provider calls are in flight. ``asyncio.wait`` hands
    back results as they finish; on deadline or cancellation the unfinished tasks
    are cancelled *and awaited*, so nothing is left dangling.
    """

    def run(
        self, requests: Sequence[LLMRequest], handler: Handler, deadline: float | None
    ) -> Outcomes:
        return _run_coroutine(self.arun(requests, handler, deadline))

    async def arun(
        self, requests: Sequence[LLMRequest], handler: Handler, deadline: float | None
    ) -> Outcomes:
        """Coroutine version, for callers that already live inside an event loop."""
        tasks = {asyncio.create_task(handler.handle_async(r), name=r.id): r for r in requests}
        pending = set(tasks)
        outcomes: Outcomes = {}
        end = None if deadline is None else time.monotonic() + deadline
        try:
            while pending:
                timeout = None if end is None else max(0.0, end - time.monotonic())
                done, pending = await asyncio.wait(
                    pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
                )
                if not done:  # deadline hit with nothing finishing
                    break
                for task in done:
                    outcomes[tasks[task].id] = task.result()
        except asyncio.CancelledError:
            await self._cancel(pending)
            raise
        if pending:
            _LOG.warning("deadline reached: cancelling %d unfinished request(s)", len(pending))
            await self._cancel(pending)
            for task in pending:
                outcomes[tasks[task].id] = handler.cancelled(tasks[task], DEADLINE_REASON)
        return outcomes

    @staticmethod
    async def _cancel(pending: set[asyncio.Task[Any]]) -> None:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


class ThreadingStrategy(Strategy, name="threading"):
    """Same contract with a thread pool; useful comparison and fallback for blocking clients.

    Threads cannot be killed: on deadline, requests not yet started are
    cancelled, while those already running are allowed to finish.
    """

    def run(
        self, requests: Sequence[LLMRequest], handler: Handler, deadline: float | None
    ) -> Outcomes:
        outcomes: Outcomes = {}
        if not requests:
            return outcomes
        pool = cf.ThreadPoolExecutor(
            max_workers=min(len(requests), handler.limit), thread_name_prefix="llm"
        )
        futures = {pool.submit(handler.handle_sync, r): r for r in requests}
        try:
            for future in cf.as_completed(futures, timeout=deadline):
                outcomes[futures[future].id] = future.result()
        except cf.TimeoutError:
            _LOG.warning("deadline reached: cancelling requests that have not started")
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        for future, request in futures.items():
            if request.id in outcomes:
                continue
            if future.done() and not future.cancelled():
                outcomes[request.id] = future.result()  # finished while shutting down
            else:
                outcomes[request.id] = handler.cancelled(request, DEADLINE_REASON)
        return outcomes
