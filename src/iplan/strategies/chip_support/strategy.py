"""Buy a pullback to the chip support in an uptrend, when a moving average agrees."""

from __future__ import annotations

from typing import ClassVar

from iplan.engine.context import Context
from iplan.engine.entries import Confirm, Entry, Touch
from iplan.engine.exits import Exit, HoldTrend, RTarget, SellStrength, TimeOnly
from iplan.engine.types import Setup
from iplan.indicators.base import IndicatorSpec
from iplan.strategies.base import register
from iplan.strategies.chip_support.params import ChipSupportParams

_CHIPS = {"A": "chips_a", "B": "chips_b"}


@register
class ChipSupport:
    name: ClassVar[str] = "chip_support"
    Params: ClassVar[type[ChipSupportParams]] = ChipSupportParams

    def versions(self, p: ChipSupportParams) -> dict[str, ChipSupportParams]:
        models = ["A", "B"] if p.model == "both" else [p.model]
        return {m: p.model_copy(update={"model": m}) for m in models}

    def indicators(self, p: ChipSupportParams) -> list[IndicatorSpec]:
        if p.model == "A":
            return [IndicatorSpec.of("chips_a", lookback_months=p.lookback_months)]
        return [IndicatorSpec.of("chips_b", decay=p.decay)]

    def setup(self, ctx: Context, p: ChipSupportParams) -> Setup | None:
        # 1. The stock is in an uptrend
        if not ctx.ma(5) > ctx.ma(10) > ctx.ma(20):
            return None
        # 2. So is its sector
        if p.market_filter and not ctx.index_uptrend():
            return None
        # 3. There is a chip support below the close
        support = ctx.support(_CHIPS[p.model], p.peaks())
        if support is None:
            return None
        # 4. A moving average sits at about the same price
        gaps = {weeks: abs(ctx.ma(weeks) / support.price - 1) for weeks in p.mas}
        nearest = min(gaps, key=gaps.__getitem__)
        if not gaps[nearest] <= p.ma_tol:
            return None
        return Setup(
            order_level=support.price,
            stop_level=support.price * (1 - p.stop),
            valid_weeks=p.order_weeks,
            cooldown_weeks=p.cooldown_weeks,
            meta={"matched_ma": nearest, "strength": support.strength},
        )

    def entries(self, p: ChipSupportParams) -> list[Entry]:
        return [Touch(), Confirm()]

    def exits(self, p: ChipSupportParams) -> list[Exit]:
        return [
            HoldTrend(start_at_r=p.trail_from_r, ma=p.trail_ma, max_weeks=p.max_weeks),
            SellStrength(target=p.target, max_weeks=p.max_weeks),
            RTarget(),
            TimeOnly(),
        ]
