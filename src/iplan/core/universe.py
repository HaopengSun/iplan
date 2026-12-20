"""Which tickers a command may use.

The 3-year rule: a ticker with less than `min_history_years` of price history
is left out of every command (scan, backtest, sweep, portfolio) and listed once
as skipped. Recent listings are picked up automatically once they have enough data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

DAYS_PER_YEAR = 365.25


def history_years(prices: pd.DataFrame, today: date) -> float:
    if prices.empty:
        return 0.0
    return (today - prices.index[0].date()).days / DAYS_PER_YEAR


def history_problem(prices: pd.DataFrame, today: date, min_years: float) -> str | None:
    """None if the ticker has enough history, else a short reason for skipping it."""
    years = history_years(prices, today)
    if years < min_years:
        since = prices.index[0].date().isoformat() if len(prices) else "never"
        return f"only {years:.1f} years of data (since {since}); needs {min_years:g}"
    return None


@dataclass
class Eligibility:
    ok: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)

    def add(self, ticker: str, problem: str | None) -> None:
        if problem is None:
            self.ok.append(ticker)
        else:
            self.skipped[ticker] = problem


def backtest_start(prices: pd.DataFrame, start: date, warmup_years: int) -> tuple[date, str | None]:
    """Move a backtest start forward when the warm-up doesn't fit before it.

    Returns the start to use and a warning when it was moved.
    """
    if prices.empty:
        return start, None
    first = prices.index[0].date()
    earliest = (pd.Timestamp(first) + pd.DateOffset(years=warmup_years)).date()
    if start >= earliest:
        return start, None
    return earliest, (
        f"history starts {first}; backtest start moved from {start} to {earliest} "
        f"to keep a {warmup_years}-year warm-up"
    )
