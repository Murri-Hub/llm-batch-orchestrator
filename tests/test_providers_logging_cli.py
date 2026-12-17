"""Providers (registry + simulated behaviours), logging, CLI. External waits are mocked."""

import io
import json
import logging
import logging.handlers
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from llm_batch_orchestrator import cli
from llm_batch_orchestrator.errors import InvalidRequestError, ProviderTimeoutError, RateLimitError
from llm_batch_orchestrator.logging_config import (
    RedactingFilter,
    redact,
    setup_logging,
)
from llm_batch_orchestrator.models import LLMRequest, TaskType
from llm_batch_orchestrator.providers import (
    FastProvider,
    Provider,
    SlowFlakyProvider,
    StrictRateLimitProvider,
)

REQUEST = LLMRequest(id="a", provider="x", task=TaskType.SUMMARY, prompt="hello world")
SLEEP = "llm_batch_orchestrator.providers.simulated.time.sleep"
ASLEEP = "llm_batch_orchestrator.providers.simulated.asyncio.sleep"


class RegistryTests(unittest.TestCase):
    def test_bundled_providers_are_registered(self) -> None:
        self.assertEqual(Provider.available(), ("fast", "slow", "strict"))

    def test_new_provider_registers_itself_without_touching_the_engine(self) -> None:
        class EchoProvider(Provider, name="echo-test"):
            def complete(self, request: LLMRequest) -> str:
                return "echo"

            async def acomplete(self, request: LLMRequest) -> str:
                return "echo"

        try:
            self.assertIn("echo-test", Provider.available())
            self.assertEqual(Provider.create("echo-test").complete(REQUEST), "echo")
            self.assertEqual(EchoProvider.name, "echo-test")
        finally:
            Provider._registry.pop("echo-test")

    def test_duplicate_name_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "already registered by FastProvider"):

            class Clash(FastProvider, name="fast"):
                pass

    def test_class_without_name_is_not_registered(self) -> None:
        class Abstractish(Provider):
            pass

        self.assertNotIn("abstractish", Provider.available())

    def test_unknown_name_lists_available(self) -> None:
        with self.assertRaisesRegex(KeyError, "available: fast, slow, strict"):
            Provider.create("gpt-nope")


class SimulatedProviderTests(unittest.IsolatedAsyncioTestCase):
    def test_fast_provider_always_answers(self) -> None:
        with mock.patch(SLEEP) as sleep:
            self.assertTrue(FastProvider().complete(REQUEST).startswith("Summary:"))
        sleep.assert_called_once_with(0.02)

    def test_slow_provider_times_out_at_the_configured_rate(self) -> None:
        with mock.patch(SLEEP):
            with self.assertRaises(ProviderTimeoutError):
                SlowFlakyProvider(timeout_rate=1.0).complete(REQUEST)
            self.assertTrue(SlowFlakyProvider(timeout_rate=0.0, seed=1).complete(REQUEST))

    def test_slow_provider_latency_varies_within_bounds(self) -> None:
        provider = SlowFlakyProvider(timeout_rate=0.0, seed=3)
        with mock.patch(SLEEP) as sleep:
            for _ in range(50):
                provider.complete(REQUEST)
        delays = [c.args[0] for c in sleep.call_args_list]
        self.assertTrue(all(0.05 <= d <= 0.4 for d in delays))
        self.assertGreater(len(set(delays)), 10)

    def test_strict_provider_rejects_over_the_window_limit_then_recovers(self) -> None:
        provider = StrictRateLimitProvider(max_requests=2, window=1.0)
        clock = {"now": 100.0}
        with (
            mock.patch(SLEEP),
            mock.patch(
                "llm_batch_orchestrator.providers.simulated.time.monotonic", lambda: clock["now"]
            ),
        ):
            provider.complete(REQUEST)
            provider.complete(REQUEST)
            with self.assertRaises(RateLimitError) as ctx:
                provider.complete(REQUEST)
            self.assertAlmostEqual(ctx.exception.retry_after or 0, 1.0)
            clock["now"] += 1.01  # window slides
            self.assertTrue(provider.complete(REQUEST))

    def test_invalid_marker_is_a_permanent_error_on_every_provider(self) -> None:
        bad = LLMRequest(id="b", provider="x", task=TaskType.SUMMARY, prompt="oops [[invalid]]")
        for provider in (FastProvider(), SlowFlakyProvider(), StrictRateLimitProvider()):
            with (
                self.subTest(provider=type(provider).__name__),
                self.assertRaises(InvalidRequestError),
            ):
                provider.complete(bad)

    async def test_async_path_uses_asyncio_sleep(self) -> None:
        with mock.patch(ASLEEP, new=mock.AsyncMock()) as asleep:
            self.assertTrue(await FastProvider(time_scale=0.5).acomplete(REQUEST))
        asleep.assert_awaited_once_with(0.01)


class LoggingTests(unittest.TestCase):
    def tearDown(self) -> None:
        setup_logging(console=False)  # closes file handlers

    def test_secrets_are_masked_and_long_text_is_truncated(self) -> None:
        self.assertNotIn("sk-abcdef123456", redact("key sk-abcdef123456 used"))
        self.assertNotIn("hunter2", redact("password=hunter2 ok"))
        self.assertNotIn("abc.def", redact("Authorization: Bearer abc.def"))
        long_prompt = "word " * 500
        out = redact(long_prompt)
        self.assertLess(len(out), 400)
        self.assertIn("truncated", out)

    def test_filter_is_applied_to_records_from_child_loggers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            setup_logging("INFO", tmp, console=False)
            logging.getLogger("llm_batch_orchestrator.engine").info(
                "calling with api_key=SECRET123"
            )
            logging.getLogger("llm_batch_orchestrator.providers.x").info("prompt: %s", "z " * 400)
            for handler in logging.getLogger("llm_batch_orchestrator").handlers:
                handler.flush()
            text = (Path(tmp) / "orchestrator.log").read_text()
            jsonl = (Path(tmp) / "orchestrator.jsonl").read_text()
        for content in (text, jsonl):
            self.assertNotIn("SECRET123", content)
            self.assertNotIn("z " * 200, content)

    def test_handlers_formatters_and_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = setup_logging("INFO", tmp, max_bytes=500, backup_count=2)
            kinds = [type(h) for h in root.handlers]
            self.assertEqual(kinds.count(logging.handlers.RotatingFileHandler), 2)
            # console, detailed text file and JSON file each use a distinct formatter
            distinct = {(type(h.formatter).__name__, h.formatter._fmt) for h in root.handlers}
            self.assertEqual(len(distinct), 3)
            self.assertIn("JsonFormatter", {name for name, _ in distinct})
            for i in range(60):
                logging.getLogger("llm_batch_orchestrator.engine").info("line %d %s", i, "x" * 40)
            files = sorted(p.name for p in Path(tmp).iterdir())
            self.assertIn("orchestrator.log.1", files)  # rotated
            self.assertNotIn("orchestrator.log.3", files)  # backup_count respected
            first = (Path(tmp) / "orchestrator.jsonl").read_text().splitlines()[0]
            self.assertEqual(json.loads(first)["logger"], "llm_batch_orchestrator.engine")

    def test_setup_is_idempotent_and_levels_can_be_overridden_per_subtree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            setup_logging("INFO", tmp)
            root = setup_logging(
                "INFO", tmp, overrides={"llm_batch_orchestrator.providers": "ERROR"}
            )
            self.assertEqual(len(root.handlers), 3)
            child = logging.getLogger("llm_batch_orchestrator.providers.simulated")
            self.assertEqual(child.getEffectiveLevel(), logging.ERROR)
            self.assertEqual(
                logging.getLogger("llm_batch_orchestrator.engine").getEffectiveLevel(),
                logging.DEBUG,
            )
            logging.getLogger("llm_batch_orchestrator.providers").setLevel(logging.NOTSET)

    def test_filter_is_installed_on_every_handler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = setup_logging("INFO", tmp)
            for handler in root.handlers:
                self.assertTrue(any(isinstance(f, RedactingFilter) for f in handler.filters))


class CliTests(unittest.TestCase):
    def tearDown(self) -> None:
        setup_logging(console=False)

    def _run(self, *argv: str) -> tuple[int, str]:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = cli.main(list(argv))
        return code, buffer.getvalue()

    def test_providers_command(self) -> None:
        code, out = self._run("providers")
        self.assertEqual(code, 0)
        self.assertIn("fast, slow, strict", out)
        self.assertIn("asyncio, sequential, threading", out)

    def test_run_demo_prints_a_json_summary(self) -> None:
        code, out = self._run("run", "--docs", "3", "--concurrency", "5")
        self.assertIn(code, (0, 1))
        summary = json.loads(out[: out.index("\n}") + 2])
        self.assertEqual(summary["succeeded"] + summary["failed"], 9)

    def test_run_from_jsonl_reports_permanent_failure_with_exit_code_1(self) -> None:
        lines = [
            {"id": "ok", "provider": "fast", "task": "summary", "prompt": "fine"},
            {"id": "ko", "provider": "fast", "task": "summary", "prompt": "bad [[invalid]]"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "in.jsonl"
            path.write_text("\n".join(json.dumps(x) for x in lines))
            code, out = self._run("run", "--input", str(path), "--strategy", "threading")
        self.assertEqual(code, 1)
        self.assertIn("FAILED ko: InvalidRequestError (permanent, 1 attempt(s))", out)

    def test_invalid_jsonl_line_is_reported_with_its_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "in.jsonl"
            path.write_text('{"id": "a", "provider": "fast", "task": "summary", "prompt": "  "}')
            with (
                self.assertLogs("llm_batch_orchestrator.cli", "ERROR") as logs,
                self.assertRaises(SystemExit),
            ):
                self._run("run", "--input", str(path))
        self.assertIn("line 1", logs.output[0])
        self.assertIn("prompt is empty", logs.output[0])

    def test_benchmark_command_runs_small(self) -> None:
        code, out = self._run(
            "benchmark", "--docs", "2", "--levels", "2", "--repeats", "1", "--time-scale", "0.01"
        )
        self.assertEqual(code, 0)
        self.assertIn("sequential", out)
        self.assertIn("threading", out)


if __name__ == "__main__":
    unittest.main()
