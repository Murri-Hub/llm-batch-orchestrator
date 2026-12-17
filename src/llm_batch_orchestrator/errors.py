"""Exception hierarchy.

The split between :class:`TransientError` and :class:`PermanentError` is the
contract the retry machinery relies on: only transient errors are retried.
"""

from __future__ import annotations


class OrchestratorError(Exception):
    """Base class for every error raised by this library."""


class TransientError(OrchestratorError):
    """A failure that may disappear if the call is repeated (worth retrying)."""

    def __init__(self, message: str = "", *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class RateLimitError(TransientError):
    """The provider answered 'too many requests' (HTTP 429 equivalent)."""


class ProviderTimeoutError(TransientError):
    """The provider did not answer in time."""


class MalformedResponseError(TransientError):
    """The provider answered, but the text does not match the expected shape."""


class PermanentError(OrchestratorError):
    """A failure that repeating the same call can never fix (never retried)."""


class InvalidRequestError(PermanentError):
    """The provider rejected the request itself (HTTP 400 equivalent)."""


class UnknownProviderError(PermanentError):
    """The request names a provider that is not available to the engine."""
