"""Simple moving averages of the weekly close."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pydantic import Field, PositiveInt

from iplan.indicators.base import Bars, IndicatorParams, register

MA_WINDOWS = (5, 10, 20)


def moving_averages(weekly: pd.DataFrame, windows: tuple[int, ...] = MA_WINDOWS) -> pd.DataFrame:
    """Columns ma5, ma10, ... on the weekly index.

    An MA is NaN until it has a full window, so the trend rule can skip those weeks.
    """
    close = weekly["close"]
    return pd.DataFrame(
        {f"ma{w}": close.rolling(w, min_periods=w).mean() for w in windows}, index=weekly.index
    )


class MAParams(IndicatorParams):
    windows: tuple[PositiveInt, ...] = Field(MA_WINDOWS, min_length=1)


@register
class MovingAverages:
    name: ClassVar[str] = "ma"
    version: ClassVar[int] = 1
    Params: ClassVar[type[IndicatorParams]] = MAParams
    cacheable: ClassVar[bool] = False  # faster to compute than to read
    uses_shares: ClassVar[bool] = False

    def compute(self, bars: Bars, params: MAParams) -> pd.DataFrame:
        return moving_averages(bars.weekly, params.windows)

    def to_arrays(self, result: Any) -> dict[str, np.ndarray]:
        raise NotImplementedError("moving averages are not cached")

    def from_arrays(self, arrays: dict[str, np.ndarray]) -> Any:
        raise NotImplementedError("moving averages are not cached")
