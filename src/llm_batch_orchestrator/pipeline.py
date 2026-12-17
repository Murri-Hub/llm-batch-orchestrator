"""Functional preparation / post-processing pipeline.

Everything here is a *pure function* over *immutable data* (frozen
dataclasses, tuples, read-only mappings): same input, same output, no I/O, no
mutation. That makes the stage trivially testable and safe to call from many
threads or tasks at once.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import reduce
from types import MappingProxyType
from typing import Any, TypeVar

from .errors import MalformedResponseError
from .models import LABELS, FailureRecord, LLMRequest, LLMResponse, TaskType

T = TypeVar("T")
MAX_DOC_CHARS = 15_000
DEFAULT_FIELDS: tuple[str, ...] = ("customer", "date", "total_amount")

PROMPT_TEMPLATES: Mapping[TaskType, str] = MappingProxyType(
    {
        TaskType.CLASSIFICATION: (
            f"Classify the document as one of {', '.join(LABELS)}.\n\n{{text}}"
        ),
        TaskType.SUMMARY: "Summarise the document in two sentences.\n\n{text}",
        TaskType.EXTRACTION: "Extract the fields {fields} as JSON.\n\n{text}",
    }
)


@dataclass(frozen=True)
class Document:
    """A source document to be processed (immutable)."""

    id: str
    text: str


@dataclass(frozen=True)
class ParsedReply:
    """A provider reply after parsing (immutable)."""

    text: str
    label: str | None = None
    extracted: Mapping[str, str] | None = None


# --------------------------------------------------------------- composition
def compose(*functions: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """Left-to-right function composition: ``compose(f, g)(x) == g(f(x))``."""
    return lambda value: reduce(lambda acc, fn: fn(acc), functions, value)


# --------------------------------------------------------------- preparation
def normalize_text(text: str) -> str:
    """Collapse all whitespace runs into single spaces."""
    return " ".join(text.split())


def truncate(text: str, limit: int = MAX_DOC_CHARS) -> str:
    """Cut ``text`` to ``limit`` characters (on a word boundary when possible)."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    return cut.rsplit(" ", 1)[0] if " " in cut else cut


prepare_text = compose(normalize_text, truncate)


def build_prompt(task: TaskType, text: str, fields: tuple[str, ...] = ()) -> str:
    """Render the prompt template of ``task`` for the (already prepared) text."""
    return PROMPT_TEMPLATES[task].format(text=text, fields=", ".join(fields))


def build_requests(document: Document, provider: str) -> tuple[LLMRequest, ...]:
    """The three requests (classification, summary, extraction) of one document."""
    text = prepare_text(document.text)
    return tuple(
        LLMRequest(
            id=f"{document.id}:{task.value}",
            provider=provider,
            task=task,
            prompt=build_prompt(task, text, fields),
            fields=fields,
        )
        for task, fields in (
            (TaskType.CLASSIFICATION, ()),
            (TaskType.SUMMARY, ()),
            (TaskType.EXTRACTION, DEFAULT_FIELDS),
        )
    )


def build_batch(
    documents: Iterable[Document], provider_for: Callable[[int], str]
) -> tuple[LLMRequest, ...]:
    """Flatten documents into one request tuple; ``provider_for(i)`` picks the provider of doc i."""
    return tuple(
        request
        for index, document in enumerate(documents)
        for request in build_requests(document, provider_for(index))
    )


def estimate_tokens(text: str, coefficient: float = 1.3) -> int:
    """Cheap token estimate: number of words times ``coefficient`` (0 for empty text)."""
    words = len(text.split())
    return max(1, round(words * coefficient)) if words else 0


# ------------------------------------------------------------ post-processing
def parse_reply(request: LLMRequest, text: str) -> ParsedReply:
    """Turn raw provider text into a :class:`ParsedReply`, or raise ``MalformedResponseError``.

    Malformed output is *transient*: LLMs are non-deterministic, so asking
    again often produces a well-formed answer.
    """
    cleaned = text.strip()
    if not cleaned:
        raise MalformedResponseError("provider returned an empty reply")
    if request.task is TaskType.CLASSIFICATION:
        label = cleaned.lower()
        if label not in LABELS:
            raise MalformedResponseError(f"label {cleaned!r} is not one of {LABELS}")
        return ParsedReply(text=label, label=label)
    if request.task is TaskType.EXTRACTION:
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise MalformedResponseError(f"extraction reply is not valid JSON: {exc.msg}") from exc
        if not isinstance(data, dict):
            raise MalformedResponseError("extraction reply must be a JSON object")
        missing = [f for f in request.fields if f not in data]
        if missing:
            raise MalformedResponseError(f"extraction reply lacks fields {missing}")
        return ParsedReply(
            text=cleaned, extracted=MappingProxyType({f: str(data[f]) for f in request.fields})
        )
    return ParsedReply(text=cleaned)


def partition(
    outcomes: Iterable[LLMResponse | FailureRecord],
) -> tuple[tuple[LLMResponse, ...], tuple[FailureRecord, ...]]:
    """Split outcomes into (successes, failures), preserving order."""
    items = tuple(outcomes)
    return (
        tuple(o for o in items if isinstance(o, LLMResponse)),
        tuple(o for o in items if isinstance(o, FailureRecord)),
    )


def count_by(key: Callable[[T], str], items: Iterable[T]) -> Mapping[str, int]:
    """Read-only histogram of ``items`` grouped by ``key``."""
    return MappingProxyType(dict(Counter(map(key, items))))
