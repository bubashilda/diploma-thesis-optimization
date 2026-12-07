"""Adapter boundary for regularly spaced univariate observations."""
from dataclasses import dataclass
from enum import Enum
from collections.abc import Iterable
from typing import Protocol

import numpy as np


class Frequency(str, Enum):
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"
    OTHER = "other"


@dataclass(frozen=True)
class Series:
    """Chronologically ordered contiguous splits. Position 1 is the first observation."""
    id: str
    frequency: Frequency
    history: tuple[float, ...]
    validation: tuple[float, ...] = ()
    test: tuple[float, ...] = ()
    description: str = ""

    def __post_init__(self):
        object.__setattr__(self, "frequency", Frequency(self.frequency))
        for name in ("history", "validation", "test"):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError(f"{name} must be a finite one-dimensional sequence")
            object.__setattr__(self, name, tuple(values.tolist()))
        if not self.history:
            raise ValueError("history must contain observations")


class DatasetAdapter(Protocol):
    def load(self) -> Iterable[Series]:
        """Yield series with explicit frequency and chronological splits."""
        ...
