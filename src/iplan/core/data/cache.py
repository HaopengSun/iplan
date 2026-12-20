"""MarketData: a parquet cache in front of a DataSource.

Files per ticker in the cache folder:
    <T>_prices.parquet    date, open, high, low, close, volume (split-adjusted)
    <T>_shares.parquet    date, shares, source (split-adjusted to match volume)
    <T>_earnings.parquet  date, is_future
    <T>_meta.json         what was fetched, when, and from where

Rules:
    - Fetched after the latest market close and the range is covered -> no network at all.
    - Otherwise download only the missing tail (with a one-week overlap) and append.
    - A split in the tail, or overlap closes that disagree, means Yahoo re-adjusted
      the history -> refetch the full history.
    - Asking for an earlier start than ever fetched -> refetch the full history.
    - force=True -> refetch everything.
    - Today's bar is dropped while the market is open: it is not a final daily bar.
    - Every write goes to a temp file and is renamed into place, so a crash never
      leaves a half-written file.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from iplan.core import clock
from iplan.core.data.shares import split_adjust_shares
from iplan.core.data.source import PRICE_COLUMNS, DataSource
from iplan.core.errors import DataUnavailable

log = logging.getLogger(__name__)

META_VERSION = 1
TAIL_OVERLAP_DAYS = 7
OVERLAP_TOLERANCE = 0.005  # 0.5% close difference on overlapping days triggers a refetch
MARKET_CLOSE = clock.MARKET_CLOSE


@dataclass
class FetchReport:
    ticker: str
    action: str  # "cache" | "tail" | "full"
    rows: int
    first: date | None
    last: date | None
    seconds: float
    warnings: list[str] = field(default_factory=list)


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def _to_date(x: Any) -> date | None:
    if x is None:
        return None
    return pd.Timestamp(x).date()


class MarketData:
    def __init__(
        self,
        source: DataSource,
        cache_dir: Path,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.source = source
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._now_fn = now or (lambda: clock.now_et())

    # -- time -------------------------------------------------------------------

    def _now(self) -> datetime:
        return self._now_fn()

    def _today(self) -> date:
        return self._now().date()

    def _last_close(self) -> datetime:
        now = self._now()
        close = datetime.combine(now.date(), MARKET_CLOSE, tzinfo=now.tzinfo)
        return close if now >= close else close - timedelta(days=1)

    def _is_fresh(self, meta: dict[str, Any], key: str = "fetched_at") -> bool:
        """Fetched after the most recent close, so a new download can't add anything."""
        stamp = meta.get(key)
        if not stamp:
            return False
        return datetime.fromisoformat(stamp) >= self._last_close()

    def _drop_partial(self, df: pd.DataFrame) -> pd.DataFrame:
        now = self._now()
        if df.empty or now.time() >= MARKET_CLOSE:
            return df
        return df[df.index < pd.Timestamp(now.date())]

    # -- paths and meta ---------------------------------------------------------

    def _path(self, ticker: str, kind: str) -> Path:
        return self.cache_dir / f"{ticker.upper()}_{kind}"

    def read_meta(self, ticker: str) -> dict[str, Any] | None:
        p = self._path(ticker, "meta.json")
        if not p.exists():
            return None
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            log.warning("%s: unreadable cache metadata, refetching", ticker)
            return None
        return meta if meta.get("version") == META_VERSION else None

    def _write_meta(self, ticker: str, meta: dict[str, Any]) -> None:
        meta = {**meta, "version": META_VERSION, "ticker": ticker.upper()}
        text = json.dumps(meta, indent=2, sort_keys=True)
        _write_atomic(self._path(ticker, "meta.json"), lambda p: p.write_text(text, "utf-8"))

    def _read_parquet(self, ticker: str, kind: str) -> pd.DataFrame | None:
        p = self._path(ticker, f"{kind}.parquet")
        return pd.read_parquet(p) if p.exists() else None

    def _write_parquet(self, ticker: str, kind: str, df: pd.DataFrame) -> None:
        _write_atomic(self._path(ticker, f"{kind}.parquet"), lambda p: df.to_parquet(p))

    # -- prices -----------------------------------------------------------------

    def update_prices(self, ticker: str, start: date, force: bool = False) -> FetchReport:
        """Make sure the cache holds prices from `start` (or listing) to the latest close."""
        ticker = ticker.upper()
        t0 = time.perf_counter()
        meta = self.read_meta(ticker) or {}
        cached = self._read_parquet(ticker, "prices")
        warnings: list[str] = []

        requested_start = _to_date(meta.get("requested_start"))
        needs_full = (
            force
            or cached is None
            or cached.empty
            or meta.get("source") != self.source.name
            or requested_start is None
            or start < requested_start
        )

        df: pd.DataFrame | None
        if needs_full:
            action, df = "full", None
        elif self._is_fresh(meta):
            action, df = "cache", cached
        else:
            assert cached is not None
            action, df, reason = self._tail(ticker, cached, meta)
            if reason:
                warnings.append(reason)
                log.info("%s: %s", ticker, reason)

        if action == "full":
            fetch_start = start
            if not force and requested_start is not None:
                fetch_start = min(start, requested_start)
            df = self._full(ticker, fetch_start)
            requested_start = fetch_start

        assert df is not None
        if action != "cache":
            prior_split = _to_date(meta.get("last_split")) if action == "tail" else None
            last_split = self._last_split(df) or prior_split
            prices = df[PRICE_COLUMNS]
            self._write_parquet(ticker, "prices", prices)
            self._write_meta(
                ticker,
                {
                    **meta,
                    "source": self.source.name,
                    "fetched_at": self._now().isoformat(),
                    "requested_start": (requested_start or start).isoformat(),
                    "first_date": prices.index[0].date().isoformat(),
                    "last_date": prices.index[-1].date().isoformat(),
                    "last_split": last_split.isoformat() if last_split else None,
                },
            )
            df = prices

        return FetchReport(
            ticker=ticker,
            action=action,
            rows=len(df),
            first=df.index[0].date() if len(df) else None,
            last=df.index[-1].date() if len(df) else None,
            seconds=time.perf_counter() - t0,
            warnings=warnings,
        )

    def _full(self, ticker: str, start: date) -> pd.DataFrame:
        df = self._drop_partial(self._clean(self.source.daily(ticker, start, None)))
        if df.empty:
            raise DataUnavailable(f"{ticker}: no price data returned (check the ticker symbol)")
        return df

    def _tail(
        self, ticker: str, cached: pd.DataFrame, meta: dict[str, Any]
    ) -> tuple[str, pd.DataFrame | None, str | None]:
        last_cached = cached.index[-1].date()
        tail_start = last_cached - timedelta(days=TAIL_OVERLAP_DAYS)
        new = self._drop_partial(self._clean(self.source.daily(ticker, tail_start, None)))
        if new.empty:
            return "tail", cached.assign(split=0.0), None

        last_split = _to_date(meta.get("last_split"))
        split_days = new.index[new["split"] > 0]
        fresh = [d.date() for d in split_days if last_split is None or d.date() > last_split]
        if fresh:
            return "full", None, f"split on {fresh[-1]}; refetched full history"

        overlap = cached.index.intersection(new.index)
        if len(overlap):
            diff = (new.loc[overlap, "close"] / cached.loc[overlap, "close"] - 1).abs().max()
            if diff > OVERLAP_TOLERANCE:
                reason = "cached history no longer matches Yahoo; refetched full history"
                return "full", None, reason

        older = cached[cached.index < new.index[0]].assign(split=0.0)
        return "tail", pd.concat([older, new[[*PRICE_COLUMNS, "split"]]]), None

    @staticmethod
    def _last_split(df: pd.DataFrame) -> date | None:
        if "split" not in df.columns:
            return None
        hits = df.index[df["split"] > 0]
        return hits[-1].date() if len(hits) else None

    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df = df.dropna(subset=["close"])
        df = df[df["volume"] > 0]  # zero-volume rows are halts or bad prints
        if "split" not in df.columns:
            df = df.assign(split=0.0)
        return df

    def prices(
        self, ticker: str, start: date | None = None, end: date | None = None
    ) -> pd.DataFrame:
        """Daily prices from the cache (run update_prices first)."""
        df = self._read_parquet(ticker, "prices")
        if df is None:
            t = ticker.upper()
            raise DataUnavailable(f"{t}: not in cache; run `iplan data fetch {t}`")
        if start:
            df = df[df.index >= pd.Timestamp(start)]
        if end:
            df = df[df.index <= pd.Timestamp(end)]
        return df

    # -- share counts -----------------------------------------------------------

    def update_shares(self, ticker: str, start: date, force: bool = False) -> str | None:
        """Refresh split-adjusted share counts once a day. Returns the source label."""
        ticker = ticker.upper()
        meta = self.read_meta(ticker) or {}
        if not force and self._is_fresh(meta, "shares_fetched_at"):
            return meta.get("shares_source")
        raw = self.source.shares(ticker, start)
        label: str | None = None
        if not raw.empty:
            adjusted = split_adjust_shares(raw, self.source.splits(ticker))
            self._write_parquet(ticker, "shares", adjusted)
            label = str(raw["source"].iloc[0])
        meta = self.read_meta(ticker) or meta
        self._write_meta(
            ticker,
            {**meta, "shares_fetched_at": self._now().isoformat(), "shares_source": label},
        )
        return label

    def shares(self, ticker: str) -> pd.DataFrame | None:
        return self._read_parquet(ticker, "shares")

    # -- earnings ---------------------------------------------------------------

    def update_earnings(self, ticker: str, force: bool = False) -> int:
        """Refresh earnings dates once a day. Returns how many dates are cached."""
        ticker = ticker.upper()
        meta = self.read_meta(ticker) or {}
        if not force and self._is_fresh(meta, "earnings_fetched_at"):
            cached = self.earnings(ticker)
            return 0 if cached is None else len(cached)
        dates = self.source.earnings(ticker)
        df = pd.DataFrame(index=pd.DatetimeIndex(dates, name="date"))
        df["is_future"] = df.index > pd.Timestamp(self._today())
        self._write_parquet(ticker, "earnings", df)
        meta = self.read_meta(ticker) or meta
        self._write_meta(ticker, {**meta, "earnings_fetched_at": self._now().isoformat()})
        return len(df)

    def earnings(self, ticker: str) -> pd.DatetimeIndex | None:
        df = self._read_parquet(ticker, "earnings")
        return None if df is None else pd.DatetimeIndex(df.index, name="date")
