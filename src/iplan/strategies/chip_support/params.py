"""Settings of the chip_support strategy. Defaults can be changed in
configs/strategies/chip_support.yaml or with --param name=value."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, PositiveInt

from iplan.indicators.chips.peaks import PeakParams
from iplan.strategies.base import StrategyParams


class ChipSupportParams(StrategyParams):
    # Chips
    model: Literal["A", "B", "both"] = "both"
    lookback_months: int = Field(36, ge=1)  # model A
    decay: float = Field(1.0, gt=0)  # model B
    bins: int = Field(100, ge=10)
    max_dist: float = Field(0.15, gt=0, lt=1)
    min_strength: float = Field(0.08, ge=0, le=1)

    # When to buy
    market_filter: bool = True  # the sector index must be in an uptrend
    mas: tuple[PositiveInt, ...] = Field((5, 10, 20), min_length=1)  # may match the support
    ma_tol: float = Field(0.02, ge=0, lt=1)
    order_weeks: int = Field(4, ge=1)
    cooldown_weeks: int = Field(4, ge=0)

    # When to sell
    stop: float = Field(0.03, gt=0, lt=1)  # stop level, below the support
    trail_from_r: float = Field(2.0, gt=0)  # hold_trend: watch the trend after this much profit
    trail_ma: PositiveInt = 10  # hold_trend
    target: float = Field(0.20, gt=0)  # sell_strength
    max_weeks: int = Field(26, ge=1)  # hold_trend and sell_strength

    def peaks(self) -> PeakParams:
        return PeakParams(bins=self.bins, max_dist=self.max_dist, min_strength=self.min_strength)
