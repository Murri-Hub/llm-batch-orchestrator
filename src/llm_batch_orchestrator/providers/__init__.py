"""Provider catalogue. Importing this package registers the bundled simulated providers."""

from .base import Provider
from .simulated import FastProvider, SimulatedProvider, SlowFlakyProvider, StrictRateLimitProvider

__all__ = [
    "FastProvider",
    "Provider",
    "SimulatedProvider",
    "SlowFlakyProvider",
    "StrictRateLimitProvider",
]
