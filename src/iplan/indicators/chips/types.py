"""What every chip model produces."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol

import numpy as np
import pandas as pd

from iplan.core.errors import DataUnavailable
from iplan.indicators.chips.grid import PriceGrid


@dataclass(frozen=True)
class ChipSnapshots:
    """One chip distribution per week end.

    Row i of `mass` uses only daily data up to and including week_ends[i].
    `warm[i]` is False while the model has less history than it needs.
    """

    grid: PriceGrid
    week_ends: pd.DatetimeIndex
    mass: np.ndarray  # float32, (weeks, buckets)
    warm: np.ndarray  # bool, (weeks,)

    def row_at(self, day: date | pd.Timestamp) -> int:
        """Index of the last completed week on or before `day`."""
        i = int(self.week_ends.searchsorted(pd.Timestamp(day), side="right")) - 1
        if i < 0:
            raise DataUnavailable(f"no completed week on or before {pd.Timestamp(day).date()}")
        return i


class ChipModel(Protocol):
    def snapshots(self, daily: pd.DataFrame, week_ends: pd.DatetimeIndex) -> ChipSnapshots: ...
