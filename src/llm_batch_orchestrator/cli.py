"""Command line entry point: ``llm-batch``.

Results are the *product* of the program, so they go to stdout through
``sys.stdout.write``; diagnostics go through the logging system.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from . import __version__
from .benchmark import format_table, make_workload, run_benchmark, run_stress, save_json
from .engine import Orchestrator
from .logging_config import setup_logging
from .models import EngineConfig, LLMRequest
from .providers.base import Provider
from .strategies import Strategy

_LOG = logging.getLogger(__name__)


def _out(text: str) -> None:
    sys.stdout.write(text + "\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-batch", description="Run batches of LLM requests concurrently."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--log-dir", default=None, help="write rotating log files here")
    parser.add_argument("-v", "--verbose", action="store_true", help="DEBUG output on the console")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="execute a batch (JSONL file or a synthetic demo)")
    run.add_argument("--input", help="JSONL file, one request object per line")
    run.add_argument("--docs", type=int, default=20, help="demo size if --input is missing")
    run.add_argument("--strategy", default="asyncio", choices=Strategy.available())
    run.add_argument("--concurrency", type=int, default=10)
    run.add_argument("--max-attempts", type=int, default=4)

    bench = sub.add_parser("benchmark", help="compare strategies and concurrency limits")
    bench.add_argument("--docs", type=int, default=40)
    bench.add_argument("--levels", type=int, nargs="+", default=[2, 5, 10, 25, 50])
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--time-scale", type=float, default=0.25)
    bench.add_argument("--output", help="also save the rows as JSON")
    bench.add_argument(
        "--stress",
        action="store_true",
        help="also run 5000 requests at limit 1000 (asyncio vs threading)",
    )

    sub.add_parser("providers", help="list registered providers and strategies")
    return parser


def _read_requests(path: str) -> list[LLMRequest]:
    """Parse a JSONL file, reporting every invalid line with its number."""
    requests: list[LLMRequest] = []
    errors = 0
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            requests.append(LLMRequest.model_validate_json(line))
        except ValidationError as exc:
            errors += 1
            for problem in exc.errors():
                where = ".".join(str(p) for p in problem["loc"]) or "request"
                _LOG.error("%s line %d, %s: %s", path, number, where, problem["msg"])
    if errors:
        raise SystemExit(f"{errors} invalid request(s) in {path}; see messages above")
    return requests


def main(argv: Sequence[str] | None = None) -> int:
    """Program entry point; returns the process exit code."""
    args = _build_parser().parse_args(argv)
    setup_logging(
        "DEBUG" if args.verbose else "INFO",
        args.log_dir,
        overrides={"llm_batch_orchestrator.providers": "WARNING"},
    )

    if args.command == "providers":
        _out("providers : " + ", ".join(Provider.available()))
        _out("strategies: " + ", ".join(Strategy.available()))
        return 0

    if args.command == "benchmark":
        rows = run_benchmark(args.docs, args.levels, args.repeats, args.time_scale)
        _out(format_table(rows))
        if args.output:
            save_json(rows, args.output)
        if args.stress:
            _out("\nstress: 5000 requests, fast provider only, limit 1000")
            stress = run_stress()
            _out(format_table(stress))
            if args.output:
                save_json(stress, Path(args.output).with_name("stress_results.json"))
        return 0

    requests = _read_requests(args.input) if args.input else list(make_workload(args.docs))
    config = EngineConfig(
        max_concurrency=args.concurrency,
        max_attempts=args.max_attempts,
        base_delay=0.02,
        max_delay=0.5,
    )
    report = Orchestrator(config, strategy=args.strategy).run(requests)
    _out(json.dumps(report.summary(), indent=2))
    for failure in report.failures.values():
        _out(
            f"FAILED {failure.request_id}: {failure.error_type} "
            f"({'transient' if failure.transient else 'permanent'}, "
            f"{failure.attempts} attempt(s)) {failure.message}"
        )
    return 0 if not report.failures else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
