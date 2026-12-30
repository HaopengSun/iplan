"""Backtest one strategy on one ticker: every version x entry rule x exit rule."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from iplan.core import clock
from iplan.core.data.cache import MarketData
from iplan.core.errors import ConfigError, DataUnavailable, InsufficientHistory
from iplan.core.io import write_atomic
from iplan.core.universe import backtest_start, history_problem
from iplan.engine.context import Market
from iplan.engine.simulator import find_setups, simulate
from iplan.engine.types import Trade
from iplan.indicators import Bars, IndicatorCache, compute
from iplan.indicators.base import parse_params
from iplan.settings import Settings, load_strategy_config
from iplan.strategies import get


@dataclass(frozen=True)
class BacktestRequest:
    ticker: str
    strategy: str = "chip_support"
    params: dict[str, Any] = field(default_factory=dict)  # on top of the strategy's YAML file
    entry: str | None = None  # None = every rule the strategy offers
    exit: str | None = None
    start: date | None = None  # None = settings.data.default_years ago
    end: date | None = None  # None = all data
    cost_bps: float = 10.0


@dataclass(frozen=True)
class VariantResult:
    version: str  # the strategy's label, e.g. the chip model
    entry: str
    exit: str
    setups: int
    trades: list[Trade]
    orders: Counter[str]


@dataclass(frozen=True)
class BacktestResult:
    ticker: str
    strategy: str
    start: date
    end: date
    variants: list[VariantResult]
    warnings: list[str]


def run_backtest(req: BacktestRequest, settings: Settings, md: MarketData) -> BacktestResult:
    strategy = get(req.strategy)
    values = {**load_strategy_config(settings.config_dir, strategy.name), **req.params}
    params = parse_params(strategy.Params, strategy.name, values)
    if req.cost_bps < 0:
        raise ConfigError("costs can't be negative")

    ticker = req.ticker.upper()
    today = clock.today_et()
    daily = md.prices(ticker, end=req.end)
    if daily.empty:
        raise DataUnavailable(f"{ticker}: no prices up to {req.end}")
    problem = history_problem(daily, today, settings.data.min_history_years)
    if problem:
        raise InsufficientHistory(f"{ticker}: {problem}")

    wanted = req.start or (today - pd.DateOffset(years=settings.data.default_years)).date()
    start, warning = backtest_start(daily, wanted, settings.data.warmup_years)
    warnings = [warning] if warning else []

    bars = Bars.from_daily(ticker, daily, shares=md.shares(ticker))
    if bars.weekly.empty or start > bars.weekly.index[-1].date():
        raise DataUnavailable(f"{ticker}: no completed week between {start} and the end")
    index_name = settings.index_for(ticker)
    index = Bars.from_daily(index_name, md.prices(index_name, end=req.end))
    warnings += _index_gaps(index, bars, start)

    cache = IndicatorCache(settings.cache_dir / "indicators")
    versions = strategy.versions(params)
    variants = []
    for label, p in versions.items():
        specs = strategy.indicators(p)
        try:
            results = compute(specs, bars, cache)
        except DataUnavailable as e:
            if len(versions) == 1:
                raise
            warnings.append(f"version {label} skipped: {e}")
            continue
        market = Market(
            bars, index, {spec.name: results[spec] for spec in specs}, md.earnings(ticker)
        )
        setups = find_setups(market, lambda ctx, p=p: strategy.setup(ctx, p), start)
        for entry in _choose(strategy.entries(p), req.entry, "entry"):
            for exit_ in _choose(strategy.exits(p), req.exit, "exit"):
                sim = simulate(market, setups, entry, exit_, req.cost_bps)
                variants.append(
                    VariantResult(
                        label, entry.name, exit_.name, len(setups), sim.trades, sim.orders
                    )
                )
    if not variants:
        raise DataUnavailable(f"{ticker}: " + "; ".join(warnings))
    end = bars.daily.index[-1].date()
    return BacktestResult(ticker, strategy.name, start, end, variants, warnings)


def _choose(rules: list[Any], name: str | None, what: str) -> list[Any]:
    chosen = [r for r in rules if name is None or r.name == name]
    if not chosen:
        raise ConfigError(
            f"Unknown {what} rule: {name} (available: {', '.join(r.name for r in rules)})"
        )
    return chosen


def _index_gaps(index: Bars, bars: Bars, start: date) -> list[str]:
    """Weeks without index data never have a setup, so say when that happens."""
    fix = f"run `iplan data fetch {bars.ticker} {index.ticker}`"
    if index.weekly.empty or index.weekly.index[0].date() > start:
        return [f"{index.ticker} has no data at the start of the backtest; {fix}"]
    if index.weekly.index[-1] < bars.weekly.index[-1]:
        return [f"{index.ticker} data ends on {index.weekly.index[-1].date()}; {fix}"]
    return []


def trades_frame(result: BacktestResult) -> pd.DataFrame:
    """The trade log: one row per trade, meta values as extra columns."""
    rows = [
        {
            "ticker": t.ticker,
            "version": v.version,
            "entry_rule": t.entry,
            "exit_rule": t.exit,
            "setup_date": t.setup_date.date(),
            "order_level": round(t.order_level, 4),
            "stop_level": round(t.stop_level, 4),
            "entry_date": t.entry_date.date(),
            "entry_price": round(t.entry_price, 4),
            "exit_date": t.exit_date.date(),
            "exit_price": round(t.exit_price, 4),
            "exit_reason": t.exit_reason,
            "weeks_held": t.weeks_held,
            "r_multiple": round(t.r_multiple, 3),
            "pct_return": round(t.pct_return, 4),
            "earnings_in_window": t.earnings_in_window,
            **{k: round(x, 4) if isinstance(x, float) else x for k, x in t.meta.items()},
        }
        for v in result.variants
        for t in v.trades
    ]
    return pd.DataFrame(rows)


def write_trades(results: Iterable[BacktestResult], path: Path) -> int:
    """Write the trade log as CSV. Returns the number of trades."""
    frames = [f for f in map(trades_frame, results) if not f.empty]
    if not frames:
        return 0
    log = pd.concat(frames, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, lambda tmp: log.to_csv(tmp, index=False))
    return len(log)
