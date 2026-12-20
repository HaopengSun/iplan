"""YFinanceSource: Yahoo Finance through the yfinance package.

Prices use history(auto_adjust=False) and keep the Close column, which is
adjusted for splits but not dividends (Adj Close is ignored). Split-only prices
match Tonghuashun and most charting platforms, so support levels can be checked
against your own charts.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any, TypeVar

import pandas as pd

from iplan.core import clock
from iplan.core.data.source import PRICE_COLUMNS, empty_daily, empty_shares
from iplan.core.errors import DataUnavailable

log = logging.getLogger(__name__)
T = TypeVar("T")


def _naive_dates(index: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        # Yahoo stamps daily bars at midnight exchange time; keep that calendar date.
        idx = idx.tz_convert(clock.ET).tz_localize(None)
    return idx.normalize()


def normalize_history(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn a yfinance history() frame into the DataSource daily() convention."""
    if raw is None or raw.empty:
        return empty_daily()
    df = raw.rename(columns=lambda c: str(c).strip().lower().replace(" ", "_"))
    missing = [c for c in PRICE_COLUMNS if c not in df.columns]
    if missing:
        raise DataUnavailable(f"price data is missing columns {missing}")
    df["split"] = df["stock_splits"].astype("float64") if "stock_splits" in df else 0.0
    df = df[[*PRICE_COLUMNS, "split"]].astype("float64")
    df.index = _naive_dates(df.index)
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


class YFinanceSource:
    name = "yfinance"

    def __init__(
        self,
        requests_per_second: float = 2.0,
        retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._min_interval = 1.0 / requests_per_second
        self._retries = retries
        self._sleep = sleep
        self._last_call = 0.0

    # -- plumbing -------------------------------------------------------------

    def _ticker(self, ticker: str) -> Any:
        import yfinance as yf  # imported lazily: slow import, and tests never need it

        return yf.Ticker(ticker)

    def _call(self, what: str, fn: Callable[[], T]) -> T:
        last_error: Exception | None = None
        for attempt in range(self._retries):
            wait = self._min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                self._sleep(wait)
            self._last_call = time.monotonic()
            try:
                return fn()
            except Exception as e:  # yfinance raises many kinds; retry them all
                last_error = e
                log.debug("%s failed (attempt %d/%d): %s", what, attempt + 1, self._retries, e)
                if attempt + 1 < self._retries:
                    self._sleep(2.0**attempt)
        raise DataUnavailable(f"{what} failed after {self._retries} tries: {last_error}")

    # -- DataSource -----------------------------------------------------------

    def daily(self, ticker: str, start: date, end: date | None = None) -> pd.DataFrame:
        end_exclusive = (end or clock.today_et()) + timedelta(days=1)  # yfinance end is exclusive
        raw = self._call(
            f"{ticker} prices",
            lambda: self._ticker(ticker).history(
                start=start.isoformat(),
                end=end_exclusive.isoformat(),
                interval="1d",
                auto_adjust=False,
                actions=True,
            ),
        )
        return normalize_history(raw)

    def splits(self, ticker: str) -> pd.Series:
        s = self._call(f"{ticker} splits", lambda: self._ticker(ticker).splits)
        if s is None or len(s) == 0:
            return pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="date"))
        s = s.astype("float64")
        s.index = _naive_dates(s.index)
        s.index.name = "date"
        return s[s > 0].sort_index()

    def shares(self, ticker: str, start: date) -> pd.DataFrame:
        t = self._ticker(ticker)
        try:
            s = self._call(f"{ticker} share history", lambda: t.get_shares_full(start=start))
        except DataUnavailable as e:
            log.info("%s: no share-count history (%s)", ticker, e)
            s = None
        if s is not None and len(s) > 0:
            s = pd.Series(s).astype("float64")
            s.index = _naive_dates(s.index)
            s = s.groupby(level=0).last().sort_index()
            s = s[s > 0]
            if len(s) > 0:
                df = pd.DataFrame({"shares": s, "source": "history"})
                df.index.name = "date"
                return df

        # Fallback: one constant value from the quote summary.
        info = self._call(f"{ticker} info", lambda: t.info) or {}
        fallbacks = (("floatShares", "info_float"), ("sharesOutstanding", "info_outstanding"))
        for key, label in fallbacks:
            val = info.get(key)
            if val:
                df = pd.DataFrame(
                    {"shares": [float(val)], "source": [label]},
                    index=pd.DatetimeIndex([pd.Timestamp(clock.today_et())], name="date"),
                )
                return df
        return empty_shares()

    def earnings(self, ticker: str) -> pd.DatetimeIndex:
        df = self._call(
            f"{ticker} earnings dates", lambda: self._ticker(ticker).get_earnings_dates(limit=100)
        )
        if df is None or len(df) == 0:
            return pd.DatetimeIndex([], name="date")
        idx = _naive_dates(df.index).unique().sort_values()
        idx.name = "date"
        return idx
