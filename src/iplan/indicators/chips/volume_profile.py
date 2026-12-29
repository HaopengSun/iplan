"""Chip model A: all volume traded in the last N months, every day counted equally."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import Field

from iplan.indicators.base import Bars, IndicatorParams, register
from iplan.indicators.chips.spread import spread_volume
from iplan.indicators.chips.types import ChipParams, ChipSnapshots


class ChipAParams(ChipParams):
    lookback_months: int = Field(36, ge=1)


@dataclass(frozen=True)
class VolumeProfile:
    """Implements ChipModel."""

    params: ChipAParams = ChipAParams()

    def snapshots(self, daily: pd.DataFrame, week_ends: pd.DatetimeIndex) -> ChipSnapshots:
        grid, spread = spread_volume(daily, self.params.bucket_pct)
        if daily.empty or not len(week_ends):
            return ChipSnapshots(
                grid,
                week_ends,
                np.zeros((len(week_ends), grid.size), dtype="float32"),
                np.zeros(len(week_ends), dtype=bool),
            )
        # Running total per bucket with a zero row first: a window is one subtraction.
        total = np.zeros((len(daily) + 1, grid.size))
        spread.toarray(out=total[1:])
        np.cumsum(total, axis=0, out=total)

        before = week_ends - pd.DateOffset(months=self.params.lookback_months)
        first = daily.index.searchsorted(before, side="right")  # first day inside the window
        last = daily.index.searchsorted(week_ends, side="right")
        mass = (total[last] - total[first]).astype("float32")
        warm = np.asarray(daily.index[0] <= before + pd.Timedelta(days=1))
        return ChipSnapshots(grid, week_ends, mass, warm)


@register
class ChipsA:
    name: ClassVar[str] = "chips_a"
    version: ClassVar[int] = 1
    Params: ClassVar[type[IndicatorParams]] = ChipAParams
    cacheable: ClassVar[bool] = True
    uses_shares: ClassVar[bool] = False

    def compute(self, bars: Bars, params: ChipAParams) -> ChipSnapshots:
        return VolumeProfile(params).snapshots(bars.daily, bars.weekly.index)

    def to_arrays(self, result: ChipSnapshots) -> dict[str, np.ndarray]:
        return result.to_arrays()

    def from_arrays(self, arrays: dict[str, np.ndarray]) -> ChipSnapshots:
        return ChipSnapshots.from_arrays(arrays)
