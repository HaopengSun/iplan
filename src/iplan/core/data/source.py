"""The DataSource protocol: everything above core.data sees only this.

yfinance is the only implementation today. A paid source with delisted
stocks would be a second implementation; nothing above core.data changes.

Frame conventions (all sources must follow them):
    daily():    DatetimeIndex named "date", tz-naive, one row per trading day, sorted,
                columns open, high, low, close, volume (split-adjusted, NOT dividend-adjusted)
                plus "split": the split ratio on that day, 0.0 when none.
    splits():   Series of split ratios indexed by tz-naive date.
    shares():   DataFrame indexed by tz-naive date, columns shares (float) and source (str),
                as reported (not split-adjusted). Empty when nothing is available.
    earnings(): DatetimeIndex of earnings dates (past and future), tz-naive.
"""

from __future__ import annotations

from datetime import date
from typing import Protocol

import pandas as pd

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]


class DataSource(Protocol):
    name: str

    def daily(self, ticker: str, start: date, end: date | None = None) -> pd.DataFrame: ...

    def splits(self, ticker: str) -> pd.Series: ...

    def shares(self, ticker: str, start: date) -> pd.DataFrame: ...

    def earnings(self, ticker: str) -> pd.DatetimeIndex: ...


def empty_daily() -> pd.DataFrame:
    df = pd.DataFrame(columns=[*PRICE_COLUMNS, "split"], dtype="float64")
    df.index = pd.DatetimeIndex([], name="date")
    return df


def empty_shares() -> pd.DataFrame:
    df = pd.DataFrame({"shares": pd.Series(dtype="float64"), "source": pd.Series(dtype="str")})
    df.index = pd.DatetimeIndex([], name="date")
    return df
