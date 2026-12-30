"""Go through history day by day and trade one variant (one entry rule + one exit rule).

Order of events on a day:
    1. at the open: carry out a sale or a buy decided at last week's close
    2. a stock held since before today: ask the exit rule
    3. a waiting order: ask the entry rule
    4. after a week's last close: ask the exit rule, then review the waiting order,
       then place a new order when nothing is held or waiting
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import date

import pandas as pd

from iplan.core.events import earnings_between
from iplan.engine.context import Context, Market
from iplan.engine.entries import Entry
from iplan.engine.exits import Exit
from iplan.engine.types import (
    OPEN_AT_END,
    STOP,
    Buy,
    Order,
    Position,
    Sell,
    SellNextOpen,
    Setup,
    SimResult,
    Trade,
)

SAME_LEVEL = 0.03  # a support within 3% of the one that failed counts as the same level
EARNINGS_WEEKS = 2  # earnings this soon after the buy count as "in the window"


def find_setups(
    market: Market, setup: Callable[[Context], Setup | None], start: date | None = None
) -> dict[int, Setup]:
    """Ask the strategy once per week, with only the data known that week.

    Returns the setups by week number. All variants share them.
    """
    first = 0 if start is None else int(market.bars.weekly.index.searchsorted(pd.Timestamp(start)))
    found = {}
    for week in range(first, len(market.bars.weekly)):
        idea = setup(market.at(week))
        if idea is not None:
            found[week] = idea
    return found


def simulate(
    market: Market, setups: dict[int, Setup], entry: Entry, exit_: Exit, cost_bps: float = 10.0
) -> SimResult:
    """Trade the setups with one entry and one exit rule, one position at a time."""
    trades: list[Trade] = []
    orders: Counter[str] = Counter()
    order: Order | None = None
    pos: Position | None = None
    buy_at_open = False
    sell_at_open: SellNextOpen | None = None
    failed: tuple[int, float] | None = None  # week and level of the last stop-out

    def fill(order: Order, day: pd.Timestamp, price: float) -> Position | None:
        if price <= order.setup.stop_level:
            orders["gap_through"] += 1
            return None
        orders["filled"] += 1
        return Position(order.setup, order.setup_date, day, price)

    def close(pos: Position, day: pd.Timestamp, sale: Sell) -> None:
        trades.append(_trade(market, pos, day, sale, entry.name, exit_.name, cost_bps))

    for day in market.days:
        # 1. At the open
        if pos and sell_at_open:
            close(pos, day.date, Sell(day.open, sell_at_open.reason))
            pos = sell_at_open = None
        if order and buy_at_open:
            pos = fill(order, day.date, day.open)
            order, buy_at_open = None, False

        # 2. Held since before today. On the day of the buy, the daily bar can't show
        #    whether the high came before or after it, so that day doesn't count.
        if pos and day.date > pos.entry_date:
            pos.highest = max(pos.highest, day.high)
            sale = exit_.on_day(pos, day)
            if sale:
                close(pos, day.date, sale)
                pos = None

        # 3. A waiting order
        if order:
            buy = entry.on_day(order, day)
            if isinstance(buy, Buy):
                pos = fill(order, day.date, buy.price)
                order = None

        # 4. After the last close of a week
        week = market.week_of_day.get(day.date)
        if week is None:
            continue
        ctx = market.at(week)
        if pos:
            if week > 0 and pos.entry_date <= market.bars.weekly.index[week - 1]:
                pos.weeks_held += 1
            decision = exit_.on_week(pos, ctx)
            if decision and decision.reason == STOP:
                failed = (week, pos.setup.order_level)
            if isinstance(decision, SellNextOpen):
                sell_at_open = decision
            elif isinstance(decision, Sell):
                close(pos, day.date, decision)
                pos = None
        if order:
            order.weeks_open += 1
            if ctx.close < order.setup.stop_level:
                orders["invalidated"] += 1
                order = None
            elif entry.on_week(order, ctx):
                buy_at_open = True
            elif order.weeks_open >= order.setup.valid_weeks:
                orders["expired"] += 1
                order = None
        if not pos and not order and week in setups:
            idea = setups[week]
            if _cooling_down(idea, week, failed):
                orders["cooldown"] += 1
            else:
                orders["placed"] += 1
                order = Order(idea, day.date)

    if pos:
        last = market.days[-1]
        close(pos, last.date, Sell(last.close, OPEN_AT_END))
    if order:
        orders["waiting"] += 1
    return SimResult(trades, orders)


def _cooling_down(setup: Setup, week: int, failed: tuple[int, float] | None) -> bool:
    if failed is None:
        return False
    failed_week, level = failed
    return (
        week - failed_week <= setup.cooldown_weeks
        and abs(setup.order_level / level - 1) <= SAME_LEVEL
    )


def _trade(
    market: Market,
    pos: Position,
    day: pd.Timestamp,
    sale: Sell,
    entry: str,
    exit_: str,
    cost_bps: float,
) -> Trade:
    paid = pos.entry_price * (1 + cost_bps / 10_000)
    received = sale.price * (1 - cost_bps / 10_000)
    soon = min(day, pos.entry_date + pd.Timedelta(weeks=EARNINGS_WEEKS))
    return Trade(
        ticker=market.bars.ticker,
        entry=entry,
        exit=exit_,
        setup_date=pos.setup_date,
        order_level=pos.setup.order_level,
        stop_level=pos.stop_level,
        entry_date=pos.entry_date,
        entry_price=pos.entry_price,
        exit_date=day,
        exit_price=sale.price,
        exit_reason=sale.reason,
        weeks_held=pos.weeks_held,
        r_multiple=(received - paid) / pos.risk,
        pct_return=received / paid - 1,
        earnings_in_window=earnings_between(market.earnings, pos.setup_date, soon),
        meta=pos.setup.meta,
    )
