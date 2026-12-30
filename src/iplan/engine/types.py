"""What the engine and the strategies pass to each other."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import pandas as pd

from iplan.core.errors import StrategyError


class Day(NamedTuple):
    """One daily bar."""

    date: pd.Timestamp
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class Setup:
    """A strategy's buy idea at one weekly close."""

    order_level: float  # the price to buy at
    stop_level: float  # a weekly close below this means the idea was wrong
    valid_weeks: int = 4  # how many weeks the buy order stays open
    cooldown_weeks: int = 0  # after a stop-out, wait this long before buying the same level again
    meta: dict[str, Any] = field(default_factory=dict)  # extra columns for the trade log

    def __post_init__(self) -> None:
        if not 0 < self.stop_level < self.order_level:
            raise StrategyError(
                f"a setup needs 0 < stop level < order level, got stop {self.stop_level} "
                f"and order {self.order_level}"
            )
        if self.valid_weeks < 1:
            raise StrategyError(
                f"a setup must be valid for at least 1 week, not {self.valid_weeks}"
            )


@dataclass
class Order:
    """A buy order that is waiting to be filled."""

    setup: Setup
    setup_date: pd.Timestamp
    weeks_open: int = 0  # completed weeks since the setup


@dataclass
class Position:
    """A stock that is held."""

    setup: Setup
    setup_date: pd.Timestamp
    entry_date: pd.Timestamp
    entry_price: float  # before costs
    weeks_held: int = 0  # completed weeks after the week of the buy
    highest: float = 0.0  # highest price since the day after the buy; 0 until then

    @property
    def stop_level(self) -> float:
        return self.setup.stop_level

    @property
    def risk(self) -> float:
        """R: what one share loses if it is sold exactly at the stop level."""
        return self.entry_price - self.stop_level


@dataclass(frozen=True)
class Buy:
    """An entry rule's answer: buy now, at this price."""

    price: float


@dataclass(frozen=True)
class BuyNextOpen:
    """An entry rule's answer: buy when the next trading day opens."""


@dataclass(frozen=True)
class Sell:
    """An exit rule's answer: sell now, at this price."""

    price: float
    reason: str


@dataclass(frozen=True)
class SellNextOpen:
    """An exit rule's answer: sell when the next trading day opens."""

    reason: str


STOP = "stop"  # the reason of a stop-out; it starts the cooldown
OPEN_AT_END = "open_at_end"  # still held when the data ran out


@dataclass(frozen=True)
class Trade:
    """One finished trade. Prices are before costs; r_multiple and pct_return are after."""

    ticker: str
    entry: str  # name of the entry rule
    exit: str  # name of the exit rule
    setup_date: pd.Timestamp
    order_level: float
    stop_level: float
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp
    exit_price: float
    exit_reason: str
    weeks_held: int
    r_multiple: float
    pct_return: float
    earnings_in_window: bool
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def open_at_end(self) -> bool:
        return self.exit_reason == OPEN_AT_END


@dataclass(frozen=True)
class SimResult:
    """The trades of one variant, and what happened to its orders.

    Order counts: placed, filled, expired, invalidated (the level broke first),
    gap_through (opened below the stop), cooldown (setup ignored after a stop-out)
    and waiting (still open when the data ended).
    """

    trades: list[Trade]
    orders: Counter[str]
