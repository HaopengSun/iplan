"""Market: all data of one backtest. Context: the part known at one weekly close.

Strategies and weekly rules only ever get a Context, so they can't see the future.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from iplan.core.errors import StrategyError
from iplan.engine.types import Day
from iplan.indicators.base import Bars
from iplan.indicators.chips.peaks import Peak, PeakParams, find_peaks, pick_support
from iplan.indicators.chips.types import ChipSnapshots
from iplan.indicators.ma import moving_averages

# The index's last completed week may end a few days before the stock's (a trading halt,
# a holiday), but an older one means the index data is missing.
_INDEX_MAX_AGE = pd.Timedelta(days=6)


@dataclass(frozen=True)
class Market:
    """Everything one backtest needs, past and future. Only the engine holds this."""

    bars: Bars
    index: Bars | None = None  # the sector index, for index_uptrend()
    indicators: Mapping[str, Any] = field(default_factory=dict)  # results by indicator name
    earnings: pd.DatetimeIndex | None = None
    _averages: dict[tuple[str, int], np.ndarray] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        for name, result in self.indicators.items():
            weeks = result.week_ends if isinstance(result, ChipSnapshots) else result.index
            if not weeks.equals(self.bars.weekly.index):
                raise ValueError(f"indicator {name} covers different weeks than the bars")

    @cached_property
    def days(self) -> list[Day]:
        prices = self.bars.daily[["open", "high", "low", "close"]].to_numpy(dtype="float64")
        return [
            Day(day, *row) for day, row in zip(self.bars.daily.index, prices.tolist(), strict=True)
        ]

    @cached_property
    def week_of_day(self) -> dict[pd.Timestamp, int]:
        """The last trading day of each completed week -> that week's number."""
        return {day: week for week, day in enumerate(self.bars.weekly.index)}

    @cached_property
    def closes(self) -> list[float]:
        return self.bars.weekly["close"].tolist()

    @cached_property
    def lows(self) -> list[float]:
        return self.bars.weekly["low"].tolist()

    def average(self, weeks: int, of_index: bool = False) -> np.ndarray:
        """The moving average for every week, calculated once."""
        key = ("index" if of_index else "stock", weeks)
        if key not in self._averages:
            bars = self.index if of_index else self.bars
            assert bars is not None
            self._averages[key] = moving_averages(bars.weekly, (weeks,))[f"ma{weeks}"].to_numpy()
        return self._averages[key]

    def at(self, week: int) -> Context:
        return Context(self, week)


class Context:
    """What is known at the close of one week."""

    def __init__(self, market: Market, week: int) -> None:
        self._market = market
        self._week = week

    @property
    def ticker(self) -> str:
        return self._market.bars.ticker

    @property
    def date(self) -> pd.Timestamp:
        """The last trading day of the week."""
        return self._market.bars.weekly.index[self._week]

    @property
    def close(self) -> float:
        return self._market.closes[self._week]

    @property
    def low(self) -> float:
        """The lowest price of the week."""
        return self._market.lows[self._week]

    @property
    def weekly(self) -> pd.DataFrame:
        """Weekly bars up to and including this week."""
        return self._market.bars.weekly.iloc[: self._week + 1]

    def ma(self, weeks: int) -> float:
        """The moving average of the weekly close; NaN while there are too few weeks."""
        return float(self._market.average(weeks)[self._week])

    def ind(self, name: str) -> Any:
        """An indicator's result up to and including this week."""
        if name not in self._market.indicators:
            raise StrategyError(f"{name} was not requested in the strategy's indicators()")
        result = self._market.indicators[name]
        if isinstance(result, ChipSnapshots):
            return result.first_weeks(self._week + 1)
        return result.iloc[: self._week + 1]

    def support(self, name: str, params: PeakParams | None = None) -> Peak | None:
        """This week's support from a chip indicator ("chips_a" or "chips_b").

        None when no price cluster qualifies, or the model still has too little history.
        """
        chips = self.ind(name)
        if not chips.warm[-1]:
            return None
        return pick_support(find_peaks(chips.grid, chips.mass[-1], self.close, params))

    def index_uptrend(self) -> bool:
        """The sector index closed above its 20-week MA, and its 10-week MA is above it too."""
        index = self._market.index
        if index is None:
            raise StrategyError(f"{self.ticker}: this rule needs the sector index's prices")
        week = int(index.weekly.index.searchsorted(self.date, side="right")) - 1
        if week < 0 or self.date - index.weekly.index[week] > _INDEX_MAX_AGE:
            return False
        ma10 = self._market.average(10, of_index=True)[week]
        ma20 = self._market.average(20, of_index=True)[week]
        return bool(index.weekly["close"].iat[week] > ma20 and ma10 > ma20)
