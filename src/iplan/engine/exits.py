"""Exit rules: when to sell. One class is one complete sell rule. Shared by every strategy.

Every rule includes the stop: a weekly close below the stop level sells at the next open.
Rules keep no state of their own; what they need to remember is on the Position.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Protocol

from iplan.engine.context import Context
from iplan.engine.types import STOP, Day, Position, Sell, SellNextOpen


class Exit(Protocol):
    name: ClassVar[str]

    def on_day(self, pos: Position, day: Day) -> Sell | None:
        """Sell today? Asked from the day after the buy."""
        ...

    def on_week(self, pos: Position, ctx: Context) -> Sell | SellNextOpen | None:
        """Sell after this week's close? Asked from the week of the buy."""
        ...


def _stopped(pos: Position, ctx: Context) -> bool:
    return ctx.close < pos.stop_level


def _at_target(day: Day, target: float) -> Sell | None:
    if day.high >= target:
        return Sell(max(day.open, target), "target")  # a gap up sells at the open
    return None


@dataclass(frozen=True)
class HoldTrend:
    """Let a winner run until its trend breaks. The main rule for growth stocks.

    Once the price has reached entry + start_at_r x R, sell after a weekly close below
    the entry price or below the moving average. If it never gets there, sell after
    max_weeks.
    """

    start_at_r: float = 2.0
    ma: int = 10
    max_weeks: int = 26
    name: ClassVar[str] = "hold_trend"

    def on_day(self, pos: Position, day: Day) -> Sell | None:
        return None

    def on_week(self, pos: Position, ctx: Context) -> Sell | SellNextOpen | None:
        if _stopped(pos, ctx):
            return SellNextOpen(STOP)
        if pos.highest >= pos.entry_price + self.start_at_r * pos.risk:
            if ctx.close < pos.entry_price:
                return SellNextOpen("back_to_entry")
            if ctx.close < ctx.ma(self.ma):
                return SellNextOpen("trend_break")
        elif pos.weeks_held >= self.max_weeks:
            return Sell(ctx.close, "time")
        return None


@dataclass(frozen=True)
class SellStrength:
    """Sell into a rise. The main rule for cyclical stocks."""

    target: float = 0.20
    max_weeks: int = 26
    name: ClassVar[str] = "sell_strength"

    def on_day(self, pos: Position, day: Day) -> Sell | None:
        return _at_target(day, pos.entry_price * (1 + self.target))

    def on_week(self, pos: Position, ctx: Context) -> Sell | SellNextOpen | None:
        if _stopped(pos, ctx):
            return SellNextOpen(STOP)
        if pos.weeks_held >= self.max_weeks:
            return Sell(ctx.close, "time")
        return None


@dataclass(frozen=True)
class RTarget:
    """Sell at a fixed multiple of the risk. A comparison rule."""

    r: float = 2.0
    name: ClassVar[str] = "2r"

    def on_day(self, pos: Position, day: Day) -> Sell | None:
        return _at_target(day, pos.entry_price + self.r * pos.risk)

    def on_week(self, pos: Position, ctx: Context) -> Sell | SellNextOpen | None:
        return SellNextOpen(STOP) if _stopped(pos, ctx) else None


@dataclass(frozen=True)
class TimeOnly:
    """Sell after a fixed number of weeks. A comparison rule."""

    max_weeks: int = 26
    name: ClassVar[str] = "time26"

    def on_day(self, pos: Position, day: Day) -> Sell | None:
        return None

    def on_week(self, pos: Position, ctx: Context) -> Sell | SellNextOpen | None:
        if _stopped(pos, ctx):
            return SellNextOpen(STOP)
        if pos.weeks_held >= self.max_weeks:
            return Sell(ctx.close, "time")
        return None
