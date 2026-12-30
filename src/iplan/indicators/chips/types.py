"""What every chip model produces."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol

import numpy as np
import pandas as pd
from pydantic import Field

from iplan.core.errors import DataUnavailable
from iplan.indicators.base import IndicatorParams
from iplan.indicators.chips.grid import PriceGrid


class ChipParams(IndicatorParams):
    """Settings every chip model has."""

    bucket_pct: float = Field(0.005, ge=0.0005, le=0.05)  # width of the fixed price buckets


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

    def first_weeks(self, count: int) -> ChipSnapshots:
        """Only the first `count` weeks; a view, so it costs nothing."""
        return ChipSnapshots(
            self.grid, self.week_ends[:count], self.mass[:count], self.warm[:count]
        )

    def to_arrays(self) -> dict[str, np.ndarray]:
        """For the indicator cache."""
        return {
            "pct": np.array(self.grid.pct),
            "k0": np.array(self.grid.k0),
            "week_ends": self.week_ends.to_numpy(dtype="datetime64[ns]"),
            "mass": self.mass,
            "warm": self.warm,
        }

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray]) -> ChipSnapshots:
        mass = arrays["mass"]
        return cls(
            PriceGrid(float(arrays["pct"]), int(arrays["k0"]), mass.shape[1]),
            pd.DatetimeIndex(arrays["week_ends"], name="date"),
            mass,
            arrays["warm"],
        )


class ChipModel(Protocol):
    def snapshots(self, daily: pd.DataFrame, week_ends: pd.DatetimeIndex) -> ChipSnapshots: ...
