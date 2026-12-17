"""Orchestrator: validates a batch, picks a strategy, builds the report.

The :class:`Handler` is the strategy-independent unit of work (one request ->
one outcome, never raises). The concurrency *strategies* in
:mod:`llm_batch_orchestrator.strategies` only decide how many handlers run at
once and how their results are collected.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Iterable, Mapping

from . import providers as _providers  # noqa: F401  (registers the bundled providers)
from .decorators import current_attempt, logged, retry, timed
from .errors import OrchestratorError, TransientError, UnknownProviderError
from .metrics import Metrics
from .models import Batch, BatchReport, EngineConfig, FailureRecord, LLMRequest, LLMResponse
from .pipeline import ParsedReply, estimate_tokens, parse_reply
from .providers.base import Provider

_LOG = logging.getLogger(__name__)


class Handler:
    """Process one request end to end: provider call, parse, retry, metrics.

    ``handle_sync`` / ``handle_async`` never raise: every error becomes a
    :class:`FailureRecord`, so one bad request cannot sink the batch.

    The decorator stack is ``retry( logged( call ) )`` with ``timed`` around the
    provider call proper, so latency means *time spent in the provider* and is
    comparable across strategies (it excludes waiting for a free slot). The
    semaphore is taken *inside* a single attempt, so the slot is released while a
    request sleeps in its backoff and other requests can use it.
    """

    def __init__(
        self, config: EngineConfig, providers: Mapping[str, Provider], metrics: Metrics
    ) -> None:
        self.config = config
        self.limit = config.max_concurrency
        self._providers = providers
        self._metrics = metrics
        self._t0 = time.perf_counter()  # batch start: LLMResponse.latency_s is measured from here
        self._thread_sem = threading.BoundedSemaphore(self.limit)
        self._async_sem: asyncio.Semaphore | None = None  # created lazily, inside the loop

        policy = retry(
            max_attempts=config.max_attempts,
            base_delay=config.base_delay,
            max_delay=config.max_delay,
            jitter=config.jitter,
            on_retry=self._on_retry,
        )
        self._attempt_sync = policy(logged(_LOG)(self._call_sync))
        self._attempt_async = policy(logged(_LOG)(self._call_async))
        self._invoke_sync = timed(metrics.record_attempt)(self._invoke_sync_raw)
        self._invoke_async = timed(metrics.record_attempt)(self._invoke_async_raw)

    # ------------------------------------------------------------ internals
    def _provider_for(self, request: LLMRequest) -> Provider:
        try:
            return self._providers[request.provider]
        except KeyError:
            raise UnknownProviderError(
                f"provider {request.provider!r} is not configured; "
                f"available: {', '.join(sorted(self._providers))}"
            ) from None

    @staticmethod
    def _invoke_sync_raw(provider: Provider, request: LLMRequest) -> str:
        return provider.complete(request)

    @staticmethod
    async def _invoke_async_raw(provider: Provider, request: LLMRequest) -> str:
        return await provider.acomplete(request)

    def _call_sync(self, request: LLMRequest) -> tuple[ParsedReply, int]:
        provider = self._provider_for(request)
        with self._thread_sem, self._metrics.in_flight():
            text = self._invoke_sync(provider, request)
        return parse_reply(request, text), current_attempt.get()

    async def _call_async(self, request: LLMRequest) -> tuple[ParsedReply, int]:
        if self._async_sem is None:  # created inside the running loop
            self._async_sem = asyncio.Semaphore(self.limit)
        provider = self._provider_for(request)
        async with self._async_sem:
            with self._metrics.in_flight():
                text = await self._invoke_async(provider, request)
        return parse_reply(request, text), current_attempt.get()

    def _on_retry(self, exc: BaseException, attempt: int, delay: float) -> None:
        self._metrics.record_retry()
        _LOG.debug("retry #%d in %.3fs after %s", attempt, delay, type(exc).__name__)

    def _success(
        self, request: LLMRequest, parsed: ParsedReply, attempts: int, elapsed: float
    ) -> LLMResponse:
        coefficient = self.config.token_coefficient
        prompt_tokens = estimate_tokens(request.prompt, coefficient)
        completion_tokens = estimate_tokens(parsed.text, coefficient)
        self._metrics.record_success(prompt_tokens, completion_tokens)
        return LLMResponse(
            request_id=request.id,
            provider=request.provider,
            task=request.task,
            text=parsed.text,
            label=parsed.label,
            extracted=dict(parsed.extracted) if parsed.extracted is not None else None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_s=elapsed,
            attempts=attempts,
        )

    def _failure(self, request: LLMRequest, exc: Exception) -> FailureRecord:
        attempts = getattr(exc, "attempts", 1)
        transient = isinstance(exc, TransientError)
        if isinstance(exc, OrchestratorError):
            _LOG.warning(
                "request %s failed after %d attempt(s): %s",
                request.id,
                attempts,
                type(exc).__name__,
            )
        else:  # a bug or an unexpected provider error: keep the traceback
            _LOG.exception("request %s crashed unexpectedly", request.id)
        self._metrics.record_failure()
        return FailureRecord(
            request_id=request.id,
            provider=request.provider,
            task=request.task,
            error_type=type(exc).__name__,
            message=str(exc) or type(exc).__name__,
            transient=transient,
            attempts=attempts,
        )

    # --------------------------------------------------------------- public
    def handle_sync(self, request: LLMRequest) -> LLMResponse | FailureRecord:
        """Blocking version of the unit of work."""
        try:
            parsed, attempts = self._attempt_sync(request)
        except Exception as exc:
            return self._failure(request, exc)
        return self._success(request, parsed, attempts, time.perf_counter() - self._t0)

    async def handle_async(self, request: LLMRequest) -> LLMResponse | FailureRecord:
        """Awaitable version of the unit of work."""
        try:
            parsed, attempts = await self._attempt_async(request)
        except Exception as exc:
            return self._failure(request, exc)
        return self._success(request, parsed, attempts, time.perf_counter() - self._t0)

    def cancelled(self, request: LLMRequest, reason: str) -> FailureRecord:
        """Failure record for a request that never completed (deadline / cancellation)."""
        self._metrics.record_failure()
        return FailureRecord(
            request_id=request.id,
            provider=request.provider,
            task=request.task,
            error_type="Cancelled",
            message=reason,
            transient=False,
            attempts=0,
        )


class Orchestrator:
    """Run batches of requests against the registered providers.

    >>> orchestrator = Orchestrator(EngineConfig(max_concurrency=20), strategy="asyncio")
    >>> report = orchestrator.run(requests)          # doctest: +SKIP
    >>> report.successes, report.failures            # doctest: +SKIP
    """

    def __init__(
        self,
        config: EngineConfig | None = None,
        *,
        strategy: str = "asyncio",
        providers: Mapping[str, Provider] | None = None,
    ) -> None:
        from .strategies import Strategy

        self.config = config or EngineConfig()
        self.strategy = Strategy.create(strategy)
        self._providers = providers

    def _providers_for_run(self) -> Mapping[str, Provider]:
        if self._providers is not None:
            return self._providers
        return {name: cls() for name, cls in Provider._registry.items()}

    def _start(self, requests: Iterable[LLMRequest]) -> tuple[Batch, Handler, Metrics]:
        batch = Batch(requests=tuple(requests))
        metrics = Metrics()
        _LOG.info(
            "batch start: %d requests, strategy=%s, max_concurrency=%d",
            len(batch.requests),
            self.strategy.name,
            self.config.max_concurrency,
        )
        return batch, Handler(self.config, self._providers_for_run(), metrics), metrics

    @staticmethod
    def _report(
        batch: Batch, outcomes: Mapping[str, LLMResponse | FailureRecord], metrics: Metrics
    ) -> BatchReport:
        """Rebuild the results in *input order*: this is what guarantees the correspondence."""
        successes: dict[str, LLMResponse] = {}
        failures: dict[str, FailureRecord] = {}
        for request in batch.requests:
            outcome = outcomes[request.id]
            if isinstance(outcome, LLMResponse):
                successes[request.id] = outcome
            else:
                failures[request.id] = outcome
        metrics.stop()
        report = BatchReport(successes=successes, failures=failures, metrics=metrics.snapshot())
        _LOG.info(
            "batch done: ok=%d failed=%d retries=%d in %.2fs",
            len(successes),
            len(failures),
            report.metrics.retries,
            report.metrics.wall_time_s,
        )
        return report

    def run(self, requests: Iterable[LLMRequest]) -> BatchReport:
        """Execute the batch with the configured strategy (blocking)."""
        batch, handler, metrics = self._start(requests)
        outcomes = self.strategy.run(batch.requests, handler, self.config.batch_timeout)
        return self._report(batch, outcomes, metrics)

    async def arun(self, requests: Iterable[LLMRequest]) -> BatchReport:
        """Awaitable ``run``; only available with the asyncio strategy."""
        from .strategies import AsyncioStrategy

        if not isinstance(self.strategy, AsyncioStrategy):
            raise TypeError("arun() requires strategy='asyncio'; use run() for the others")
        batch, handler, metrics = self._start(requests)
        outcomes = await self.strategy.arun(batch.requests, handler, self.config.batch_timeout)
        return self._report(batch, outcomes, metrics)
