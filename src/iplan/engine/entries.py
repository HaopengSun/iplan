"""Entry rules: how a buy order gets filled. Shared by every strategy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Protocol

from iplan.engine.context import Context
from iplan.engine.types import Buy, BuyNextOpen, Day, Order


class Entry(Protocol):
    name: ClassVar[str]

    def on_day(self, order: Order, day: Day) -> Buy | None:
        """Does the order fill today?"""
        ...

    def on_week(self, order: Order, ctx: Context) -> BuyNextOpen | None:
        """After this week's close: buy at the next open?"""
        ...


@dataclass(frozen=True)
class Touch:
    """Buy as soon as the price reaches the order level."""

    name: ClassVar[str] = "touch"

    def on_day(self, order: Order, day: Day) -> Buy | None:
        level = order.setup.order_level
        if day.low <= level:
            return Buy(min(day.open, level))  # a gap down fills at the open
        return None

    def on_week(self, order: Order, ctx: Context) -> BuyNextOpen | None:
        return None


@dataclass(frozen=True)
class Confirm:
    """Wait for a week that dips to the order level but closes at or above it."""

    name: ClassVar[str] = "confirm"

    def on_day(self, order: Order, day: Day) -> Buy | None:
        return None

    def on_week(self, order: Order, ctx: Context) -> BuyNextOpen | None:
        if ctx.low <= order.setup.order_level <= ctx.close:
            return BuyNextOpen()
        return None
