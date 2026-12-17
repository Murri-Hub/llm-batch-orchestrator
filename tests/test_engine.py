"""Engine tests: happy path, retry, no-retry, concurrency limit, out-of-order, deadline."""

import asyncio
import threading
import time
import unittest

from llm_batch_orchestrator import Orchestrator
from llm_batch_orchestrator.errors import (
    InvalidRequestError,
    MalformedResponseError,
    ProviderTimeoutError,
    RateLimitError,
)
from llm_batch_orchestrator.models import LLMRequest, TaskType
from llm_batch_orchestrator.strategies import Strategy

from .helpers import ConcurrencyProbe, config, make_provider, summary_requests

STRATEGIES = ("sequential", "asyncio", "threading")


class HappyPathTests(unittest.TestCase):
    def test_all_requests_succeed_with_every_strategy(self) -> None:
        for name in STRATEGIES:
            with self.subTest(strategy=name):
                provider = make_provider()
                requests = summary_requests(12)
                report = Orchestrator(
                    config(max_concurrency=4), strategy=name, providers={"mock": provider}
                ).run(requests)
                self.assertEqual(len(report.successes), 12)
                self.assertEqual(report.failures, {})
                self.assertEqual(provider.complete.call_count + provider.acomplete.call_count, 12)
                self.assertEqual(report.metrics.succeeded, 12)
                self.assertEqual(report.metrics.retries, 0)

    def test_three_task_types_are_parsed_and_validated(self) -> None:
        requests = [
            LLMRequest(id="c", provider="mock", task=TaskType.CLASSIFICATION, prompt="doc"),
            LLMRequest(id="s", provider="mock", task=TaskType.SUMMARY, prompt="doc"),
            LLMRequest(
                id="e",
                provider="mock",
                task=TaskType.EXTRACTION,
                prompt="doc",
                fields=("customer", "total_amount"),
            ),
        ]
        report = Orchestrator(config(), providers={"mock": make_provider()}).run(requests)
        self.assertIn(report.successes["c"].label, ("invoice", "contract", "report", "other"))
        self.assertTrue(report.successes["s"].text.startswith("Summary:"))
        self.assertEqual(set(report.successes["e"].extracted or {}), {"customer", "total_amount"})

    def test_metrics_estimate_tokens_from_words(self) -> None:
        request = [
            LLMRequest(id="a", provider="mock", task=TaskType.SUMMARY, prompt="one two three four")
        ]
        provider = make_provider(reply=lambda r: "five six seven eight nine ten")
        report = Orchestrator(config(token_coefficient=2.0), providers={"mock": provider}).run(
            request
        )
        self.assertEqual(report.metrics.prompt_tokens, 8)  # 4 words * 2.0
        self.assertEqual(report.metrics.completion_tokens, 12)  # 6 words * 2.0
        self.assertEqual(report.metrics.total_tokens, 20)


class RetryTests(unittest.TestCase):
    @staticmethod
    def _flaky(failures: int, error: Exception):
        """Fail the first ``failures`` calls of each request id, then succeed."""
        seen: dict[str, int] = {}
        lock = threading.Lock()

        def before(request: LLMRequest) -> None:
            with lock:
                seen[request.id] = seen.get(request.id, 0) + 1
                if seen[request.id] <= failures:
                    raise error

        return before

    def test_transient_errors_are_retried_until_success(self) -> None:
        for name in STRATEGIES:
            for error in (RateLimitError("429", retry_after=0.0), ProviderTimeoutError("t/o")):
                with self.subTest(strategy=name, error=type(error).__name__):
                    provider = make_provider(before=self._flaky(2, error))
                    report = Orchestrator(
                        config(max_attempts=4), strategy=name, providers={"mock": provider}
                    ).run(summary_requests(5))
                    self.assertEqual(len(report.successes), 5)
                    self.assertTrue(all(r.attempts == 3 for r in report.successes.values()))
                    self.assertEqual(report.metrics.retries, 10)  # 5 requests * 2 retries
                    self.assertEqual(report.metrics.attempts, 15)

    def test_permanent_errors_are_never_retried(self) -> None:
        for name in STRATEGIES:
            with self.subTest(strategy=name):
                provider = make_provider(before=self._flaky(99, InvalidRequestError("bad request")))
                report = Orchestrator(
                    config(max_attempts=5), strategy=name, providers={"mock": provider}
                ).run(summary_requests(3))
                calls = provider.complete.call_count + provider.acomplete.call_count
                self.assertEqual(calls, 3)  # exactly one call each
                self.assertEqual(report.metrics.retries, 0)
                failure = report.failures["r0"]
                self.assertEqual(failure.error_type, "InvalidRequestError")
                self.assertFalse(failure.transient)
                self.assertEqual(failure.attempts, 1)

    def test_transient_error_that_never_recovers_is_reported_after_max_attempts(self) -> None:
        provider = make_provider(before=self._flaky(99, ProviderTimeoutError("t/o")))
        report = Orchestrator(config(max_attempts=3), providers={"mock": provider}).run(
            summary_requests(2)
        )
        failure = report.failures["r1"]
        self.assertEqual(
            (failure.error_type, failure.transient, failure.attempts),
            ("ProviderTimeoutError", True, 3),
        )

    def test_malformed_reply_is_treated_as_transient(self) -> None:
        replies = iter(["not a label", "invoice"])
        provider = make_provider(reply=lambda r: next(replies))
        request = [LLMRequest(id="c", provider="mock", task=TaskType.CLASSIFICATION, prompt="x")]
        report = Orchestrator(config(), providers={"mock": provider}).run(request)
        self.assertEqual(report.successes["c"].label, "invoice")
        self.assertEqual(report.successes["c"].attempts, 2)
        self.assertTrue(issubclass(MalformedResponseError, Exception))

    def test_unknown_provider_fails_only_that_request(self) -> None:
        good = summary_requests(2)
        bad = LLMRequest(id="x", provider="nope", task=TaskType.SUMMARY, prompt="doc")
        report = Orchestrator(config(), providers={"mock": make_provider()}).run([*good, bad])
        self.assertEqual(set(report.successes), {"r0", "r1"})
        self.assertEqual(report.failures["x"].error_type, "UnknownProviderError")
        self.assertIn("mock", report.failures["x"].message)  # tells which providers exist


class PartialFailureTests(unittest.TestCase):
    def test_failures_do_not_lose_successful_work_and_keep_their_cause(self) -> None:
        def before(request: LLMRequest) -> None:
            if request.id in ("r1", "r4"):
                raise InvalidRequestError(f"rejected {request.id}")

        for name in STRATEGIES:
            with self.subTest(strategy=name):
                report = Orchestrator(
                    config(), strategy=name, providers={"mock": make_provider(before=before)}
                ).run(summary_requests(6))
                self.assertEqual(list(report.successes), ["r0", "r2", "r3", "r5"])
                self.assertEqual(list(report.failures), ["r1", "r4"])
                self.assertIn("rejected r4", report.failures["r4"].message)
                self.assertEqual(report.metrics.succeeded, 4)
                self.assertEqual(report.metrics.failed, 2)


class ConcurrencyLimitTests(unittest.TestCase):
    def _probe_provider(self, probe: ConcurrencyProbe):
        def before(request: LLMRequest) -> None:
            probe.enter()

        provider = make_provider(delay=lambda r: 0.02, before=before)
        # wrap so we also see when calls end
        sync_inner, async_inner = provider.complete.side_effect, provider.acomplete.side_effect

        def sync_call(request: LLMRequest) -> str:
            try:
                return sync_inner(request)
            finally:
                probe.exit()

        async def async_call(request: LLMRequest) -> str:
            try:
                return await async_inner(request)
            finally:
                probe.exit()

        provider.complete.side_effect, provider.acomplete.side_effect = sync_call, async_call
        return provider

    def test_in_flight_calls_never_exceed_the_limit(self) -> None:
        for name in ("asyncio", "threading"):
            for limit in (1, 3, 7):
                with self.subTest(strategy=name, limit=limit):
                    probe = ConcurrencyProbe()
                    report = Orchestrator(
                        config(max_concurrency=limit),
                        strategy=name,
                        providers={"mock": self._probe_provider(probe)},
                    ).run(summary_requests(30))
                    self.assertEqual(len(report.successes), 30)
                    self.assertLessEqual(probe.peak, limit)  # never above the ceiling
                    self.assertEqual(probe.peak, limit)  # ...and the ceiling is used
                    self.assertLessEqual(report.metrics.peak_in_flight, limit)

    def test_latency_metric_excludes_time_spent_waiting_for_a_slot(self) -> None:
        """With limit 1 and 6 x 30 ms calls the batch takes ~180 ms, but each call ~30 ms."""
        for name in ("asyncio", "threading"):
            with self.subTest(strategy=name):
                report = Orchestrator(
                    config(max_concurrency=1),
                    strategy=name,
                    providers={"mock": make_provider(delay=lambda r: 0.03)},
                ).run(summary_requests(6))
                self.assertGreater(report.metrics.wall_time_s, 0.17)
                self.assertLess(report.metrics.latency_p95_s, 0.09)

    def test_asyncio_slot_is_released_while_a_request_waits_to_retry(self) -> None:
        """Limit 1, 4 requests that each time out once then wait 0.1 s before retrying.

        If a request kept its slot while sleeping, the four waits would add up to ~0.4 s;
        since the slot is released they overlap and the batch takes ~0.1 s.
        """
        failed_once: set[str] = set()

        def before(request: LLMRequest) -> None:
            if request.id not in failed_once:
                failed_once.add(request.id)
                raise ProviderTimeoutError("first try times out")

        started = time.perf_counter()
        report = Orchestrator(
            config(max_concurrency=1, max_attempts=2, base_delay=0.1, max_delay=0.1),
            strategy="asyncio",
            providers={"mock": make_provider(before=before)},
        ).run(summary_requests(4))
        self.assertEqual(len(report.successes), 4)
        self.assertLess(time.perf_counter() - started, 0.25)


class OutOfOrderTests(unittest.TestCase):
    def test_results_match_requests_even_when_completion_order_is_reversed(self) -> None:
        count = 10
        completion_order: list[str] = []
        lock = threading.Lock()

        def reply(request: LLMRequest) -> str:
            with lock:
                completion_order.append(request.id)
            return f"echo {request.id}"

        # r0 is slowest, r9 fastest -> completion order is the reverse of the input order
        provider = make_provider(reply=reply, delay=lambda r: 0.01 * (count - int(r.id[1:])))
        for name in ("asyncio", "threading"):
            completion_order.clear()
            with self.subTest(strategy=name):
                requests = summary_requests(count)
                report = Orchestrator(
                    config(max_concurrency=count), strategy=name, providers={"mock": provider}
                ).run(requests)
                self.assertNotEqual(
                    completion_order, [r.id for r in requests]
                )  # truly out of order
                self.assertEqual(list(report.successes), [r.id for r in requests])  # input order
                for request in requests:
                    self.assertEqual(report.successes[request.id].text, f"echo {request.id}")


class DeadlineAndCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_deadline_cancels_unfinished_requests_and_returns_the_rest(self) -> None:
        provider = make_provider(delay=lambda r: 0.01 if r.id in ("r0", "r1") else 5.0)
        orchestrator = Orchestrator(
            config(max_concurrency=10, batch_timeout=0.2), providers={"mock": provider}
        )
        started = time.perf_counter()
        report = await orchestrator.arun(summary_requests(5))
        self.assertLess(time.perf_counter() - started, 2.0)  # did not wait for the 5 s calls
        self.assertEqual(list(report.successes), ["r0", "r1"])
        self.assertEqual({f.error_type for f in report.failures.values()}, {"Cancelled"})
        self.assertEqual(len(report.successes) + len(report.failures), 5)
        self.assertEqual(asyncio.all_tasks(), {asyncio.current_task()})  # nothing left dangling

    async def test_external_cancellation_leaves_no_orphan_tasks(self) -> None:
        provider = make_provider(delay=lambda r: 5.0)
        task = asyncio.create_task(
            Orchestrator(config(), providers={"mock": provider}).arun(summary_requests(8))
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(asyncio.all_tasks(), {asyncio.current_task()})

    async def test_blocking_run_works_inside_a_running_loop_like_jupyter(self) -> None:
        report = Orchestrator(config(), providers={"mock": make_provider()}).run(
            summary_requests(3)
        )
        self.assertEqual(len(report.successes), 3)

    async def test_arun_rejects_non_asyncio_strategy(self) -> None:
        with self.assertRaises(TypeError):
            await Orchestrator(config(), strategy="threading").arun([])


class ThreadingDeadlineTests(unittest.TestCase):
    def test_deadline_cancels_requests_not_yet_started(self) -> None:
        provider = make_provider(delay=lambda r: 0.15)
        report = Orchestrator(
            config(max_concurrency=2, batch_timeout=0.1),
            strategy="threading",
            providers={"mock": provider},
        ).run(summary_requests(8))
        self.assertEqual(len(report.successes) + len(report.failures), 8)
        self.assertTrue(report.failures)
        self.assertEqual({f.error_type for f in report.failures.values()}, {"Cancelled"})


class ValidationAtTheBoundaryTests(unittest.TestCase):
    def test_duplicate_ids_are_rejected_before_any_call(self) -> None:
        provider = make_provider()
        requests = summary_requests(2) + summary_requests(1)  # r0 twice
        with self.assertRaisesRegex(ValueError, "duplicated request id"):
            Orchestrator(config(), providers={"mock": provider}).run(requests)
        provider.complete.assert_not_called()
        provider.acomplete.assert_not_called()

    def test_empty_batch_returns_an_empty_report(self) -> None:
        report = Orchestrator(config(), providers={"mock": make_provider()}).run([])
        self.assertEqual((report.successes, report.failures), ({}, {}))


class StrategyRegistryTests(unittest.TestCase):
    def test_new_strategy_registers_itself_and_is_usable_by_name(self) -> None:
        class ReverseSequential(Strategy, name="reverse-test"):
            def run(self, requests, handler, deadline):  # type: ignore[no-untyped-def]
                return {r.id: handler.handle_sync(r) for r in reversed(requests)}

        try:
            self.assertIn("reverse-test", Strategy.available())
            report = Orchestrator(
                config(), strategy="reverse-test", providers={"mock": make_provider()}
            ).run(summary_requests(3))
            self.assertEqual(list(report.successes), ["r0", "r1", "r2"])  # order restored anyway
        finally:
            Strategy._registry.pop("reverse-test")

    def test_unknown_strategy_lists_the_available_ones(self) -> None:
        with self.assertRaisesRegex(KeyError, "available: asyncio"):
            Orchestrator(strategy="gevent")


if __name__ == "__main__":
    unittest.main()
