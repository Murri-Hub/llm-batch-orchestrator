"""Composable decorators: :func:`retry`, :func:`timed`, :func:`logged`.

All three work on plain functions *and* coroutine functions, preserve the
wrapped function's metadata (``functools.wraps``) and can be stacked in any
order. ``retry`` is the only one with control flow; ``timed`` and ``logged``
are just "do something around the call" and share one helper.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import logging
import random
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import Any, TypeVar

from .errors import TransientError

F = TypeVar("F", bound=Callable[..., Any])

#: Number of the attempt currently executing (1-based). Set by :func:`retry`
#: so that the wrapped function can report how many tries a result needed.
#: A ContextVar is isolated per thread and per asyncio task, so concurrent
#: calls never see each other's value.
current_attempt: ContextVar[int] = ContextVar("current_attempt", default=1)


def backoff_delay(
    attempt: int,
    base_delay: float,
    max_delay: float,
    *,
    jitter: bool = True,
    retry_after: float | None = None,
) -> float:
    """Pure function: seconds to wait before retrying after ``attempt`` failed.

    Exponential growth ``base * 2**(attempt-1)`` capped at ``max_delay``. With
    ``jitter`` the delay is drawn from the upper half of that ceiling
    ("equal jitter"), which de-synchronises clients that failed together. A
    server-provided ``retry_after`` hint is honoured when larger.
    """
    if attempt < 1:
        raise ValueError(f"attempt must be >= 1, got {attempt}")
    ceiling = min(max_delay, base_delay * 2.0 ** (attempt - 1))
    delay = ceiling / 2 + random.uniform(0, ceiling / 2) if jitter else ceiling
    if retry_after is not None:
        # Spread clients that were all told the same "retry after" so they do not
        # come back in the same instant (thundering herd).
        hint = retry_after * (1 + random.uniform(0, 0.5)) if jitter else retry_after
        delay = max(delay, hint)
    return delay


def retry(
    *,
    max_attempts: int = 3,
    base_delay: float = 0.1,
    max_delay: float = 2.0,
    jitter: bool = True,
    retry_on: tuple[type[BaseException], ...] = (TransientError,),
    on_retry: Callable[[BaseException, int, float], None] | None = None,
) -> Callable[[F], F]:
    """Retry the wrapped call on ``retry_on`` errors with exponential backoff.

    Any other exception (e.g. a permanent error) propagates immediately. When
    attempts run out, the last exception is re-raised. Every exception that
    leaves the wrapper carries an ``attempts`` attribute with the number of
    tries made, so callers can report it.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    def decide(exc: Exception, attempt: int) -> float:
        """Return the delay before the next attempt, or re-raise ``exc``."""
        exc.attempts = attempt  # type: ignore[attr-defined]
        if not isinstance(exc, retry_on) or attempt >= max_attempts:
            raise exc
        delay = backoff_delay(
            attempt,
            base_delay,
            max_delay,
            jitter=jitter,
            retry_after=getattr(exc, "retry_after", None),
        )
        if on_retry is not None:
            on_retry(exc, attempt, delay)
        return delay

    def decorator(func: F) -> F:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                attempt = 1
                while True:
                    token = current_attempt.set(attempt)
                    try:
                        return await func(*args, **kwargs)
                    except Exception as exc:
                        delay = decide(exc, attempt)
                    finally:
                        current_attempt.reset(token)
                    await asyncio.sleep(delay)
                    attempt += 1

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            attempt = 1
            while True:
                token = current_attempt.set(attempt)
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    delay = decide(exc, attempt)
                finally:
                    current_attempt.reset(token)
                time.sleep(delay)
                attempt += 1

        return sync_wrapper  # type: ignore[return-value]

    return decorator


def _around(
    context_factory: Callable[
        [Callable[..., Any], tuple[Any, ...]], contextlib.AbstractContextManager[Any]
    ],
) -> Callable[[F], F]:
    """Build a decorator that runs each call inside ``context_factory(func, args)``.

    A ``with`` block spans an ``await`` just as well as a plain call, so one
    implementation serves sync and async functions.
    """

    def decorator(func: F) -> F:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with context_factory(func, args):
                    return await func(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with context_factory(func, args):
                return func(*args, **kwargs)

        return sync_wrapper  # type: ignore[return-value]

    return decorator


def timed(on_elapsed: Callable[[float], None] | None = None) -> Callable[[F], F]:
    """Measure the wall-clock duration of each call (also when it raises)."""

    @contextlib.contextmanager
    def measure(func: Callable[..., Any], args: tuple[Any, ...]) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            if on_elapsed is not None:
                on_elapsed(time.perf_counter() - start)

    return _around(measure)


def describe_arg(arg: Any) -> str:
    """Log-safe description of an argument: its type and ``id`` only, never its content."""
    ident = getattr(arg, "id", None)
    return f"{type(arg).__name__}(id={ident})" if ident is not None else type(arg).__name__


def logged(logger: logging.Logger, level: int = logging.DEBUG) -> Callable[[F], F]:
    """Log start / success / failure of each call without ever printing argument values."""

    @contextlib.contextmanager
    def log_call(func: Callable[..., Any], args: tuple[Any, ...]) -> Iterator[None]:
        who = f"{func.__qualname__}({', '.join(describe_arg(a) for a in args[-1:])})"
        logger.log(level, "start %s", who)
        try:
            yield
        except Exception as exc:
            logger.log(level, "failed %s: %s", who, type(exc).__name__)
            raise
        logger.log(level, "ok %s", who)

    return _around(log_call)
