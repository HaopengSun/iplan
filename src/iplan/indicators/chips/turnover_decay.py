"""Chip model B: follow the shares as they change hands (like Tonghuashun's 筹码分布).

Every day, the part of the company that traded is taken evenly from all existing
chips and moved to that day's prices. Old chips fade, faster in a stock that
trades heavily for its size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import Field

from iplan.core.data.shares import clean_shares, shares_daily
from iplan.core.errors import DataUnavailable
from iplan.indicators.base import Bars, IndicatorParams, register
from iplan.indicators.chips.spread import spread_volume
from iplan.indicators.chips.types import ChipParams, ChipSnapshots

# The model starts by putting every chip at the first day's prices, which is a guess.
# Its results count as settled once no more than this share of that guess is left.
SETTLED = 0.05


class ChipBParams(ChipParams):
    decay: float = Field(1.0, gt=0)  # 衰减系数: 2 fades old chips about twice as fast


@dataclass(frozen=True)
class TurnoverDecay:
    """Implements ChipModel. `shares` holds split-adjusted share counts by report date."""

    shares: pd.DataFrame
    params: ChipBParams = ChipBParams()

    def turnover(self, daily: pd.DataFrame) -> np.ndarray:
        """Share of the company that changed hands each day, between 0 and 1."""
        outstanding = shares_daily(clean_shares(self.shares), daily.index)["shares"]
        traded = daily["volume"].to_numpy(dtype="float64") / outstanding.to_numpy()
        return np.minimum(1.0, self.params.decay * traded)

    def snapshots(self, daily: pd.DataFrame, week_ends: pd.DatetimeIndex) -> ChipSnapshots:
        grid, spread = spread_volume(daily, self.params.bucket_pct)
        mass = np.zeros((len(week_ends), grid.size), dtype="float32")
        warm = np.zeros(len(week_ends), dtype=bool)
        if daily.empty or not len(week_ends):
            return ChipSnapshots(grid, week_ends, mass, warm)

        turnover = self.turnover(daily)
        turnover[0] = 1.0  # the starting guess: everyone bought on the first day
        volume = daily["volume"].to_numpy(dtype="float64")
        last_days = daily.index.searchsorted(week_ends, side="right") - 1
        week_of_day = {int(day): week for week, day in enumerate(last_days)}
        chips = np.zeros(grid.size)  # always adds up to 1
        guess_left = 1.0
        for day, moved in enumerate(turnover):
            chips *= 1 - moved
            touched = slice(spread.indptr[day], spread.indptr[day + 1])
            chips[spread.indices[touched]] += moved * spread.data[touched] / volume[day]
            if day:
                guess_left *= 1 - moved
            if day in week_of_day:
                mass[week_of_day[day]] = chips
                warm[week_of_day[day]] = guess_left <= SETTLED
        return ChipSnapshots(grid, week_ends, mass, warm)


@register
class ChipsB:
    name: ClassVar[str] = "chips_b"
    version: ClassVar[int] = 1
    Params: ClassVar[type[IndicatorParams]] = ChipBParams
    cacheable: ClassVar[bool] = True
    uses_shares: ClassVar[bool] = True

    def compute(self, bars: Bars, params: ChipBParams) -> ChipSnapshots:
        if bars.shares is None or bars.shares.empty:
            raise DataUnavailable(
                f"{bars.ticker}: chip model B needs share counts; none are cached"
            )
        return TurnoverDecay(bars.shares, params).snapshots(bars.daily, bars.weekly.index)

    def to_arrays(self, result: ChipSnapshots) -> dict[str, np.ndarray]:
        return result.to_arrays()

    def from_arrays(self, arrays: dict[str, np.ndarray]) -> ChipSnapshots:
        return ChipSnapshots.from_arrays(arrays)
