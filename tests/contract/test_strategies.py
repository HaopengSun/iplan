"""Checks every registered strategy must pass. A new strategy is included automatically."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import et, make_daily
from iplan.engine.context import Market
from iplan.engine.simulator import find_setups, simulate
from iplan.indicators import Bars, compute
from iplan.strategies import get, names

NOW = et(2026, 12, 18)
SEEDS = (0, 3, 5)
CUTS = (0.7, 0.85, 0.95)


def _shares(daily: pd.DataFrame) -> pd.DataFrame:
    index = pd.date_range(daily.index[0], daily.index[-1], freq="QS")
    return pd.DataFrame({"shares": 1e9, "source": "history"}, index=index)


def _bars(seed: int, until: pd.Timestamp | None = None) -> tuple[Bars, Bars]:
    stock = make_daily(start="2012-01-02", seed=seed)
    index = make_daily(start="2012-01-02", seed=seed + 100)
    # A steady rise with waves: gives trends, pullbacks and supports.
    for df, phase in ((stock, 0.0), (index, 0.3)):
        days = np.arange(len(df))
        wave = np.exp(0.0004 * days + 0.12 * np.sin(days / 60 + phase))
        df[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]].mul(
            wave, axis=0
        )
    shares = _shares(stock)
    if until is not None:
        stock, index = stock[:until], index[:until]
        shares = shares[:until]
    # On a cut in mid-week, "now" is that day: the week is unfinished, as it would be live.
    now = NOW if until is None else et(until.year, until.month, until.day)
    return (
        Bars.from_daily("TEST", stock, now=now, shares=shares),
        Bars.from_daily("IDX", index, now=now),
    )


def _run(name: str, seed: int, until: pd.Timestamp | None = None) -> dict:
    """{version: (setups by date, {variant: trades})}"""
    strategy = get(name)
    bars, index = _bars(seed, until)
    out = {}
    for label, p in strategy.versions(strategy.Params()).items():
        specs = strategy.indicators(p)
        results = compute(specs, bars)
        market = Market(bars, index, {s.name: results[s] for s in specs})
        setups = find_setups(market, lambda ctx, p=p: strategy.setup(ctx, p))
        trades = {
            (entry.name, exit_.name): simulate(market, setups, entry, exit_).trades
            for entry in strategy.entries(p)
            for exit_ in strategy.exits(p)
        }
        out[label] = ({bars.weekly.index[w]: s for w, s in setups.items()}, trades)
    return out


@pytest.fixture(scope="module", params=[(n, s) for n in names() for s in SEEDS], ids=str)
def full(request):
    name, seed = request.param
    return name, seed, _run(name, seed)


def _same_setup(a, b) -> bool:
    return (a.order_level, a.stop_level, a.valid_weeks) == pytest.approx(
        (b.order_level, b.stop_level, b.valid_weeks)
    )


def test_the_sample_data_has_setups_and_trades(full):
    """Otherwise the checks below would pass without checking anything."""
    _, _, result = full
    assert sum(len(setups) for setups, _ in result.values()) >= 10
    assert sum(len(t) for _, trades in result.values() for t in trades.values()) >= 10


@pytest.mark.parametrize("part", CUTS)
def test_the_future_never_changes_a_setup_or_a_finished_trade(full, part):
    name, seed, result = full
    days = _bars(seed)[0].daily.index
    until = days[int(len(days) * part)]
    cut = _run(name, seed, until)
    for label, (setups, trades) in result.items():
        early, early_trades = cut[label]
        known = {d: s for d, s in setups.items() if d in _bars(seed, until)[0].weekly.index}
        assert early.keys() == known.keys()
        assert all(_same_setup(early[d], known[d]) for d in known)
        for variant, all_trades in trades.items():
            finished = [t for t in early_trades[variant] if not t.open_at_end]
            expected = [t for t in all_trades if t.exit_date <= until and not t.open_at_end]
            assert [(t.entry_date, t.exit_date, t.exit_reason) for t in finished] == [
                (t.entry_date, t.exit_date, t.exit_reason) for t in expected
            ]
            assert [t.r_multiple for t in finished] == pytest.approx(
                [t.r_multiple for t in expected]
            )


def test_same_input_gives_the_same_result(full):
    name, seed, result = full
    assert _run(name, seed) == result


def test_trades_make_sense(full):
    _, _, result = full
    for _, trades in result.values():
        for variant in trades.values():
            for t in variant:
                assert t.setup_date < t.entry_date <= t.exit_date
                assert t.stop_level < t.entry_price
            for before, after in zip(variant, variant[1:], strict=False):
                assert before.exit_date <= after.entry_date, "one position at a time"


@pytest.mark.parametrize("name", names())
def test_rule_names_are_unique(name):
    strategy = get(name)
    for p in strategy.versions(strategy.Params()).values():
        for rules in (strategy.entries(p), strategy.exits(p)):
            assert len({r.name for r in rules}) == len(rules)
        specs = [s.name for s in strategy.indicators(p)]
        assert len(set(specs)) == len(specs)
