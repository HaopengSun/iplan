"""Spread each day's volume over the prices it traded at.

Only the day's range, close and total volume are known, so volume is assumed to
form a triangle from the low to the high, peaking at the typical price
(high + low + close) / 3.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from iplan.indicators.chips.grid import PriceGrid, bucket_of


def spread_volume(daily: pd.DataFrame, pct: float) -> tuple[PriceGrid, sparse.csr_matrix]:
    """Returns the grid and a (days x buckets) matrix; each row sums to that day's volume."""
    if daily.empty:
        return PriceGrid(pct, 0, 0), sparse.csr_matrix((0, 0))
    ohlc = daily[["open", "high", "low", "close"]].to_numpy(dtype="float64")
    close = ohlc[:, 3]
    volume = daily["volume"].to_numpy(dtype="float64")
    # Use the widest range of the day's prices, so a bad high or low can't exclude the close.
    low, high = np.nanmin(ohlc, axis=1), np.nanmax(ohlc, axis=1)
    if not (low > 0).all():
        raise ValueError("chip distribution needs prices above zero")
    peak = (high + low + close) / 3

    k_low, k_high = bucket_of(low, pct), bucket_of(high, pct)
    k0 = int(k_low.min())
    grid = PriceGrid(pct, k0, int(k_high.max()) - k0 + 1)

    # One entry per (day, bucket) the day touched.
    counts = k_high - k_low + 1
    ends = np.cumsum(counts)
    starts = ends - counts
    day = np.repeat(np.arange(len(daily)), counts)
    col = np.arange(ends[-1]) - np.repeat(starts, counts) + np.repeat(k_low - k0, counts)

    def share_below(price: np.ndarray) -> np.ndarray:
        """Share of the day's triangle below a price."""
        lo, hi, top = low[day], high[day], peak[day]
        x = np.clip(price, lo, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            rising = (x - lo) ** 2 / ((hi - lo) * (top - lo))
            falling = 1 - (hi - x) ** 2 / ((hi - lo) * (hi - top))
        return np.where(x <= top, rising, falling)

    edges = grid.edges
    below_left, below_right = share_below(edges[col]), share_below(edges[col + 1])
    # Pin each day's ends to 0 and 1: no volume is lost to rounding, and a day that
    # stays inside one bucket (even low == high) puts everything there.
    below_left[starts] = 0.0
    below_right[ends - 1] = 1.0
    weights = (below_right - below_left) * volume[day]
    return grid, sparse.csr_matrix((weights, (day, col)), shape=(len(daily), grid.size))
