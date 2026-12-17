"""Common provider interface.

To add a provider, subclass :class:`Provider` with a ``name=`` class keyword
and implement the two call methods. Nothing else has to change: the engine
looks providers up by name in the auto-populated catalogue.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from ..models import LLMRequest
from ..registry import AutoRegister


class Provider(AutoRegister, ABC):
    """An external LLM service.

    Two entry points on purpose: ``acomplete`` for the asyncio strategy and
    ``complete`` for the threading / sequential strategies. A real HTTP
    provider would implement the first with an async client and the second
    with a blocking one.

    Implementations must raise :class:`~llm_batch_orchestrator.errors.TransientError`
    subclasses for failures worth retrying and
    :class:`~llm_batch_orchestrator.errors.PermanentError` subclasses otherwise.
    """

    _registry: ClassVar[dict[str, type[Provider]]] = {}

    @abstractmethod
    def complete(self, request: LLMRequest) -> str:
        """Blocking call; returns the raw text of the model's reply."""

    @abstractmethod
    async def acomplete(self, request: LLMRequest) -> str:
        """Awaitable call; returns the raw text of the model's reply."""
