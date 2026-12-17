"""llm_batch_orchestrator: run batches of LLM requests concurrently, safely and measurably."""

import logging

from .engine import Orchestrator
from .errors import (
    InvalidRequestError,
    PermanentError,
    ProviderTimeoutError,
    RateLimitError,
    TransientError,
)
from .logging_config import setup_logging
from .models import (
    Batch,
    BatchReport,
    EngineConfig,
    FailureRecord,
    LLMRequest,
    LLMResponse,
    TaskType,
)
from .providers import Provider

__version__ = "0.1.0"

# Library etiquette: stay silent unless the application configures logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "Batch",
    "BatchReport",
    "EngineConfig",
    "FailureRecord",
    "InvalidRequestError",
    "LLMRequest",
    "LLMResponse",
    "Orchestrator",
    "PermanentError",
    "Provider",
    "ProviderTimeoutError",
    "RateLimitError",
    "TaskType",
    "TransientError",
    "setup_logging",
]
