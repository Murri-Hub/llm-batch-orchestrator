"""Validated data models for everything that crosses a system boundary.

Input side: :class:`LLMRequest`, :class:`Batch`, :class:`EngineConfig`.
Output side: :class:`LLMResponse`, :class:`FailureRecord`, :class:`BatchReport`.
Error messages are written for the *user of the library*: they say what is
wrong, show the offending value and hint at the fix.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_PROMPT_CHARS = 20_000
LABELS: tuple[str, ...] = ("invoice", "contract", "report", "other")
_FIELD_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


class TaskType(str, Enum):
    """The three LLM calls made for every document."""

    CLASSIFICATION = "classification"
    SUMMARY = "summary"
    EXTRACTION = "extraction"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LLMRequest(_Frozen):
    """One call to be forwarded to a provider."""

    id: str = Field(min_length=1, max_length=64)
    provider: str = Field(min_length=1)
    task: TaskType
    prompt: str
    fields: tuple[str, ...] = ()

    @field_validator("prompt")
    @classmethod
    def _clean_prompt(cls, value: str) -> str:
        """Strip, then reject empty prompts, control characters and oversize text."""
        value = value.strip()
        if not value:
            raise ValueError("prompt is empty (or only whitespace): nothing to send")
        control = sorted(
            {hex(ord(c)) for c in value if unicodedata.category(c) == "Cc" and c not in "\n\t\r"}
        )
        if control:
            raise ValueError(
                f"prompt contains control characters {control}; remove them (bad PDF/OCR export?)"
            )
        if len(value) > MAX_PROMPT_CHARS:
            raise ValueError(
                f"prompt has {len(value)} characters, the limit is {MAX_PROMPT_CHARS}; "
                "split or truncate the document before building the request"
            )
        return value

    @model_validator(mode="after")
    def _check_fields_match_task(self) -> LLMRequest:
        """``fields`` is mandatory (and well formed) for extraction, forbidden otherwise."""
        if self.task is TaskType.EXTRACTION:
            if not self.fields:
                raise ValueError("task 'extraction' needs at least one name in 'fields'")
            invalid = [f for f in self.fields if not _FIELD_NAME.match(f)]
            if invalid:
                raise ValueError(
                    f"invalid field names {invalid}: use lower snake_case such as 'total_amount'"
                )
            duplicates = sorted(f for f, n in Counter(self.fields).items() if n > 1)
            if duplicates:
                raise ValueError(f"duplicate field names {duplicates} in 'fields'")
        elif self.fields:
            raise ValueError(f"'fields' is only valid for extraction, not for '{self.task.value}'")
        return self


class Batch(_Frozen):
    """A collection of requests; ids must be unique because they are the result keys."""

    requests: tuple[LLMRequest, ...]

    @field_validator("requests")
    @classmethod
    def _unique_ids(cls, value: tuple[LLMRequest, ...]) -> tuple[LLMRequest, ...]:
        """Results are keyed by request id, so a duplicate would silently overwrite a result."""
        repeated = sorted(i for i, n in Counter(r.id for r in value).items() if n > 1)
        if repeated:
            shown = ", ".join(repeated[:5]) + (" ..." if len(repeated) > 5 else "")
            raise ValueError(
                f"{len(repeated)} duplicated request id(s): {shown}. "
                "Request ids must be unique: they are used to match results to requests"
            )
        return value


class EngineConfig(_Frozen):
    """Tunable behaviour of the orchestrator."""

    max_concurrency: int = Field(default=10, ge=1, le=1000)
    max_attempts: int = Field(default=4, ge=1, le=20)
    base_delay: float = Field(default=0.1, ge=0)
    max_delay: float = Field(default=2.0, ge=0)
    jitter: bool = True
    batch_timeout: float | None = Field(default=None, gt=0)
    token_coefficient: float = Field(default=1.3, gt=0)

    @model_validator(mode="after")
    def _backoff_is_coherent(self) -> EngineConfig:
        """A cap below the base delay would make the backoff silently flat."""
        if self.max_delay < self.base_delay:
            raise ValueError(
                f"max_delay ({self.max_delay}) must be >= base_delay ({self.base_delay}); "
                "otherwise the exponential backoff can never grow"
            )
        return self


class LLMResponse(_Frozen):
    """Successful, validated outcome of one request."""

    request_id: str
    provider: str
    task: TaskType
    text: str
    label: str | None = None
    extracted: dict[str, str] | None = None
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    latency_s: float = Field(ge=0)  # seconds from batch start to completion (queueing included)
    attempts: int = Field(ge=1)

    @model_validator(mode="after")
    def _payload_matches_task(self) -> LLMResponse:
        """Each task must carry the payload it promises (a label, fields, or text)."""
        if not self.text.strip():
            raise ValueError("provider returned an empty text")
        if self.task is TaskType.CLASSIFICATION and self.label not in LABELS:
            raise ValueError(f"classification label {self.label!r} is not one of {LABELS}")
        if self.task is TaskType.EXTRACTION and not self.extracted:
            raise ValueError("extraction response has no extracted fields")
        return self


class FailureRecord(_Frozen):
    """A request that did not succeed, with its cause."""

    request_id: str
    provider: str
    task: TaskType
    error_type: str
    message: str
    transient: bool
    attempts: int = Field(ge=0)


class MetricsSnapshot(_Frozen):
    """Immutable execution metrics of one run."""

    succeeded: int
    failed: int
    retries: int
    attempts: int
    prompt_tokens: int
    completion_tokens: int
    wall_time_s: float
    latency_mean_s: float  # latencies are per provider call (time inside the provider only)
    latency_p50_s: float
    latency_p95_s: float
    peak_in_flight: int

    @property
    def total_tokens(self) -> int:
        """Estimated tokens exchanged (prompts + completions)."""
        return self.prompt_tokens + self.completion_tokens

    @property
    def requests_per_s(self) -> float:
        """Completed requests (ok + failed) per wall-clock second."""
        return (self.succeeded + self.failed) / self.wall_time_s if self.wall_time_s else 0.0


class BatchReport(_Frozen):
    """Result of a run. Both dicts follow the *input order*, keyed by request id."""

    successes: dict[str, LLMResponse]
    failures: dict[str, FailureRecord]
    metrics: MetricsSnapshot

    def summary(self) -> dict[str, Any]:
        """Compact, JSON-friendly digest of the run."""
        causes = Counter(f.error_type for f in self.failures.values())
        return {
            "succeeded": len(self.successes),
            "failed": len(self.failures),
            "failure_causes": dict(causes),
            **self.metrics.model_dump(),
            "total_tokens": self.metrics.total_tokens,
            "requests_per_s": round(self.metrics.requests_per_s, 2),
        }
