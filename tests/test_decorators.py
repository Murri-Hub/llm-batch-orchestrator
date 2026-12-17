"""Tests for the composable decorators (developed test-first, see docs/TDD.md)."""

import asyncio
import logging
import unittest
from unittest import mock

from llm_batch_orchestrator.decorators import (
    backoff_delay,
    current_attempt,
    logged,
    retry,
    timed,
)
from llm_batch_orchestrator.errors import InvalidRequestError, TransientError


class BackoffDelayTests(unittest.TestCase):
    def test_grows_exponentially_without_jitter(self) -> None:
        delays = [backoff_delay(n, 0.1, 10.0, jitter=False) for n in (1, 2, 3, 4)]
        self.assertEqual(delays, [0.1, 0.2, 0.4, 0.8])

    def test_is_capped_by_max_delay(self) -> None:
        self.assertEqual(backoff_delay(20, 0.1, 1.0, jitter=False), 1.0)

    def test_jitter_stays_between_half_and_full_ceiling(self) -> None:
        for _ in range(200):
            self.assertTrue(0.2 <= backoff_delay(3, 0.1, 10.0, jitter=True) <= 0.4)

    def test_retry_after_hint_wins_when_larger(self) -> None:
        self.assertEqual(backoff_delay(1, 0.1, 1.0, jitter=False, retry_after=0.7), 0.7)

    def test_jitter_spreads_the_retry_after_hint_to_avoid_a_thundering_herd(self) -> None:
        delays = {backoff_delay(1, 0.01, 0.02, jitter=True, retry_after=1.0) for _ in range(100)}
        self.assertTrue(all(1.0 <= d <= 1.5 for d in delays))
        self.assertGreater(len(delays), 50)  # not all clients wake at the same instant

    def test_rejects_attempt_below_one(self) -> None:
        with self.assertRaises(ValueError):
            backoff_delay(0, 0.1, 1.0)


class RetrySyncTests(unittest.TestCase):
    def test_retries_transient_errors_then_succeeds(self) -> None:
        fn = mock.Mock(side_effect=[TransientError("x"), TransientError("y"), "ok"])
        wrapped = retry(max_attempts=3, base_delay=0)(fn)
        self.assertEqual(wrapped(), "ok")
        self.assertEqual(fn.call_count, 3)

    def test_does_not_retry_permanent_errors(self) -> None:
        fn = mock.Mock(side_effect=InvalidRequestError("bad"))
        wrapped = retry(max_attempts=5, base_delay=0)(fn)
        with self.assertRaises(InvalidRequestError):
            wrapped()
        self.assertEqual(fn.call_count, 1)

    def test_gives_up_after_max_attempts_and_reports_attempts(self) -> None:
        fn = mock.Mock(side_effect=TransientError("always"))
        wrapped = retry(max_attempts=3, base_delay=0)(fn)
        with self.assertRaises(TransientError) as ctx:
            wrapped()
        self.assertEqual(fn.call_count, 3)
        self.assertEqual(ctx.exception.attempts, 3)  # type: ignore[attr-defined]

    def test_on_retry_callback_is_called_once_per_retry(self) -> None:
        seen: list[int] = []
        fn = mock.Mock(side_effect=[TransientError("a"), TransientError("b"), "ok"])
        wrapped = retry(
            max_attempts=3, base_delay=0, on_retry=lambda exc, attempt, delay: seen.append(attempt)
        )(fn)
        wrapped()
        self.assertEqual(seen, [1, 2])

    def test_current_attempt_is_visible_inside_the_call(self) -> None:
        seen: list[int] = []

        def flaky() -> str:
            seen.append(current_attempt.get())
            if len(seen) < 3:
                raise TransientError("again")
            return "ok"

        retry(max_attempts=3, base_delay=0)(flaky)()
        self.assertEqual(seen, [1, 2, 3])

    def test_sleeps_with_the_computed_delay(self) -> None:
        fn = mock.Mock(side_effect=[TransientError("a"), "ok"])
        with mock.patch("llm_batch_orchestrator.decorators.time.sleep") as sleep:
            retry(max_attempts=2, base_delay=0.5, jitter=False)(fn)()
        sleep.assert_called_once_with(0.5)


class RetryAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_function_is_retried(self) -> None:
        fn = mock.AsyncMock(side_effect=[TransientError("a"), "ok"])
        wrapped = retry(max_attempts=3, base_delay=0)(fn)
        self.assertEqual(await wrapped(), "ok")
        self.assertEqual(fn.await_count, 2)
        self.assertTrue(asyncio.iscoroutinefunction(wrapped))

    async def test_async_permanent_error_is_not_retried(self) -> None:
        fn = mock.AsyncMock(side_effect=InvalidRequestError("bad"))
        with self.assertRaises(InvalidRequestError):
            await retry(max_attempts=4, base_delay=0)(fn)()
        self.assertEqual(fn.await_count, 1)


class MetadataAndCompositionTests(unittest.TestCase):
    def test_decorators_preserve_function_metadata(self) -> None:
        def original(x: int) -> int:
            """Original docstring."""
            return x

        for deco in (retry(), timed(), logged(logging.getLogger("t"))):
            wrapped = deco(original)
            self.assertEqual(wrapped.__name__, "original")
            self.assertEqual(wrapped.__doc__, "Original docstring.")
            self.assertIs(wrapped.__wrapped__, original)  # type: ignore[attr-defined]

    def test_decorators_compose_in_any_order(self) -> None:
        elapsed: list[float] = []

        @retry(max_attempts=2, base_delay=0)
        @timed(on_elapsed=elapsed.append)
        @logged(logging.getLogger("compose"))
        def f(box: list[int]) -> str:
            box.append(1)
            if len(box) < 2:
                raise TransientError("once")
            return "done"

        self.assertEqual(f([]), "done")
        self.assertEqual(len(elapsed), 2)  # timed saw both attempts
        self.assertEqual(f.__name__, "f")

    def test_timed_reports_elapsed_even_on_error(self) -> None:
        elapsed: list[float] = []

        @timed(on_elapsed=elapsed.append)
        def boom() -> None:
            raise InvalidRequestError("x")

        with self.assertRaises(InvalidRequestError):
            boom()
        self.assertEqual(len(elapsed), 1)

    def test_logged_never_writes_argument_values(self) -> None:
        class Req:
            id = "req-1"
            prompt = "TOP SECRET PROMPT"

        @logged(logging.getLogger("secret.test"))
        def call(request: Req) -> str:
            return "ok"

        with self.assertLogs("secret.test", level="DEBUG") as captured:
            call(Req())
        joined = "\n".join(captured.output)
        self.assertIn("req-1", joined)
        self.assertNotIn("TOP SECRET", joined)


if __name__ == "__main__":
    unittest.main()
