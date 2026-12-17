"""Benchmark: same workload, different strategies and concurrency limits.

The workload is 3 requests per document spread over the three simulated
providers (fast / slow / strict). Everything is deterministic except the
scheduler, so each configuration is repeated and the *median* run is reported.
"""

from __future__ import annotations

import json
import random
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .engine import Orchestrator
from .models import BatchReport, EngineConfig, LLMRequest, TaskType
from .pipeline import Document, build_batch
from .providers.simulated import FastProvider, SlowFlakyProvider, StrictRateLimitProvider

PROVIDER_CYCLE = ("fast", "slow", "strict")
_VOCABULARY = (
    "invoice contract payment customer delivery order amount agreement report quarter "
    "supplier balance tax shipment review clause renewal penalty account service"
).split()


def make_documents(count: int, seed: int = 7) -> tuple[Document, ...]:
    """Reproducible synthetic documents of 60-160 words."""
    rng = random.Random(seed)
    return tuple(
        Document(
            id=f"doc{i:04d}",
            text=" ".join(rng.choices(_VOCABULARY, k=rng.randint(60, 160))),
        )
        for i in range(count)
    )


def make_workload(documents: int, seed: int = 7) -> tuple[LLMRequest, ...]:
    """``3 * documents`` requests, documents assigned to providers round-robin."""
    return build_batch(
        make_documents(documents, seed), lambda i: PROVIDER_CYCLE[i % len(PROVIDER_CYCLE)]
    )


def make_providers(time_scale: float, seed: int) -> dict[str, object]:
    """Fresh simulated providers (fresh rate-limit window) for one run."""
    return {
        "fast": FastProvider(time_scale=time_scale, seed=seed),
        "slow": SlowFlakyProvider(time_scale=time_scale, seed=seed),
        "strict": StrictRateLimitProvider(time_scale=time_scale, seed=seed),
    }


@dataclass(frozen=True)
class BenchRow:
    """One measured configuration."""

    strategy: str
    concurrency: int
    wall_time_s: float
    requests_per_s: float
    speedup: float
    succeeded: int
    failed: int
    retries: int
    peak_in_flight: int
    latency_p95_s: float


def run_once(
    requests: Sequence[LLMRequest], strategy: str, concurrency: int, time_scale: float, seed: int
) -> BatchReport:
    """Execute the workload once with fresh providers."""
    config = EngineConfig(
        max_concurrency=concurrency,
        max_attempts=6,
        base_delay=0.04 * time_scale,
        max_delay=1.0 * time_scale,
    )
    orchestrator = Orchestrator(
        config,
        strategy=strategy,
        providers=make_providers(time_scale, seed),  # type: ignore[arg-type]
    )
    return orchestrator.run(requests)


def run_benchmark(
    documents: int = 40,
    levels: Iterable[int] = (2, 5, 10, 25, 50),
    repeats: int = 3,
    time_scale: float = 0.25,
    seed: int = 7,
) -> list[BenchRow]:
    """Sequential baseline + every (strategy, level) pair; median wall time of ``repeats`` runs."""
    requests = make_workload(documents, seed)
    plan = [("sequential", 1)] + [(s, n) for s in ("asyncio", "threading") for n in levels]
    rows: list[BenchRow] = []
    baseline = 0.0
    for strategy, concurrency in plan:
        reports = [
            run_once(requests, strategy, concurrency, time_scale, seed + r)
            for r in range(1 if strategy == "sequential" else repeats)
        ]
        median = sorted(reports, key=lambda rep: rep.metrics.wall_time_s)[len(reports) // 2]
        m = median.metrics
        if strategy == "sequential":
            baseline = m.wall_time_s
        rows.append(
            BenchRow(
                strategy=strategy,
                concurrency=concurrency,
                wall_time_s=round(statistics.median(r.metrics.wall_time_s for r in reports), 3),
                requests_per_s=round(m.requests_per_s, 1),
                speedup=round(baseline / m.wall_time_s, 1),
                succeeded=m.succeeded,
                failed=m.failed,
                retries=m.retries,
                peak_in_flight=m.peak_in_flight,
                latency_p95_s=round(m.latency_p95_s, 3),
            )
        )
    return rows


def run_stress(requests: int = 5000, limit: int = 1000, repeats: int = 3) -> list[BenchRow]:
    """Many requests on the fast provider only, very high concurrency: asyncio vs threading.

    Here the provider never limits throughput, so what is left to measure is the
    cost of the concurrency machinery itself (tasks vs OS threads).
    """
    workload = tuple(
        LLMRequest(id=f"s{i}", provider="fast", task=TaskType.SUMMARY, prompt=f"doc {i}")
        for i in range(requests)
    )
    rows: list[BenchRow] = []
    for strategy in ("asyncio", "threading"):
        reports = [run_once(workload, strategy, limit, 1.0, seed) for seed in range(repeats)]
        median = sorted(reports, key=lambda rep: rep.metrics.wall_time_s)[len(reports) // 2]
        m = median.metrics
        rows.append(
            BenchRow(
                strategy,
                limit,
                round(m.wall_time_s, 3),
                round(m.requests_per_s, 1),
                0.0,
                m.succeeded,
                m.failed,
                m.retries,
                m.peak_in_flight,
                round(m.latency_p95_s, 3),
            )
        )
    return rows


def format_table(rows: Sequence[BenchRow]) -> str:
    """Plain-text table of benchmark rows."""
    columns = ("strategy", "limit", "wall s", "req/s", "speedup", "ok", "fail", "retries", "peak")
    widths = (11, 6, 9, 8, 9, 5, 6, 9, 6)
    header = "".join(
        f"{c:<{w}}" if i == 0 else f"{c:>{w}}"
        for i, (c, w) in enumerate(zip(columns, widths, strict=True))
    )
    header += f"{'call p95':>10}"
    lines = [header, "-" * len(header)]
    for r in rows:
        speedup = f"{r.speedup:.1f}x" if r.speedup else "-"
        lines.append(
            f"{r.strategy:<11}{r.concurrency:>6}{r.wall_time_s:>9.2f}{r.requests_per_s:>8.1f}"
            f"{speedup:>9}{r.succeeded:>5}{r.failed:>6}{r.retries:>9}{r.peak_in_flight:>6}"
            f"{r.latency_p95_s:>10.3f}"
        )
    return "\n".join(lines)


def save_json(rows: Sequence[BenchRow], path: str | Path) -> None:
    """Write the rows as JSON (consumed by the notebook for plotting)."""
    Path(path).write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
