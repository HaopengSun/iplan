"""Price buckets with fixed edges.

Bucket k covers prices from (1 + pct)^k up to (1 + pct)^(k + 1), so every bucket
is the same percentage wide and always sits at the same prices. Edges never
depend on the data: if they did, a later high would move the buckets of an
earlier week and leak the future into a backtest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def bucket_of(price: np.ndarray, pct: float) -> np.ndarray:
    """The fixed bucket number k for each price."""
    return np.floor(np.log(price) / math.log1p(pct)).astype(np.int64)


@dataclass(frozen=True)
class PriceGrid:
    """A run of `size` fixed buckets starting at bucket number k0."""

    pct: float
    k0: int
    size: int

    @property
    def log_edges(self) -> np.ndarray:
        return (self.k0 + np.arange(self.size + 1)) * math.log1p(self.pct)

    @property
    def edges(self) -> np.ndarray:
        return np.exp(self.log_edges)

    @property
    def centres(self) -> np.ndarray:
        return np.exp((self.k0 + np.arange(self.size) + 0.5) * math.log1p(self.pct))
