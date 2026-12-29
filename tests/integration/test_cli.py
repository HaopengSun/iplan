from __future__ import annotations

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import FakeSource, et, make_daily
from iplan.cli import common
from iplan.cli import data as data_cmd
from iplan.cli.app import app
from iplan.core import clock

runner = CliRunner()


@pytest.fixture(autouse=True)
def wide_console():
    """Rich truncates tables to the terminal width; tests read whole cells."""
    old = common.console.width
    common.console.width = 200
    yield
    common.console.width = old


@pytest.fixture
def fake(monkeypatch):
    sources = {
        "NVDA": make_daily(start="2005-01-03", end="2026-12-18"),
        "NEWCO": make_daily(start="2025-06-02", end="2026-12-18", seed=1),
    }

    class MultiSource(FakeSource):
        def daily(self, ticker, start, end=None):
            self.frame = sources.get(ticker, make_daily().iloc[0:0])
            return super().daily(ticker, start, end)

    src = MultiSource(earnings=["2027-02-25"])
    monkeypatch.setattr(data_cmd, "make_source", lambda settings: src)
    monkeypatch.setattr(clock, "now_et", lambda: et(2026, 12, 18, 18))
    return src


def test_fetch_then_cached_second_run(fake, isolated_home):
    first = runner.invoke(app, ["data", "fetch", "NVDA"])
    assert first.exit_code == 0, first.output
    assert "downloaded" in first.output
    assert (isolated_home / "cache" / "NVDA_prices.parquet").exists()

    second = runner.invoke(app, ["data", "fetch", "NVDA"])
    assert second.exit_code == 0, second.output
    assert "cached" in second.output
    assert len(fake.daily_calls()) == 1, "second run makes no price request"


def test_short_history_is_flagged_and_bad_ticker_fails(fake):
    r = runner.invoke(app, ["data", "fetch", "NVDA", "NEWCO", "NOPE"])
    assert r.exit_code == 1, r.output  # partial failure
    assert "NEWCO: only 1.5 years" in r.output
    assert "NOPE: no price data" in r.output


def test_all_failed_exit_code(fake):
    assert runner.invoke(app, ["data", "fetch", "NOPE"]).exit_code == 3


def test_info_and_bars(fake):
    runner.invoke(app, ["data", "fetch", "NVDA"])
    info = runner.invoke(app, ["data", "info", "NVDA"])
    assert info.exit_code == 0, info.output
    assert "Eligible" in info.output and "2027-02-25" in info.output

    bars = runner.invoke(app, ["data", "bars", "NVDA", "--weeks", "3"])
    assert bars.exit_code == 0, bars.output
    assert "2026-12-18" in bars.output


def test_chips(fake, isolated_home):
    runner.invoke(app, ["data", "fetch", "NVDA"])
    r = runner.invoke(app, ["data", "chips", "nvda", "--date", "2020-06-10", "--history", "3"])
    assert r.exit_code == 0, r.output
    assert "week ending 2020-06-05" in r.output
    assert "Chips in profit" in r.output and "Price peaks" in r.output
    assert "2020-05-22" in r.output and "2020-05-15" not in r.output
    assert len(list((isolated_home / "cache" / "indicators").glob("NVDA_chips_a_*.npz"))) == 1


def test_chips_problems(fake):
    assert runner.invoke(app, ["data", "chips", "NVDA"]).exit_code == 3  # not fetched
    runner.invoke(app, ["data", "fetch", "NVDA", "NEWCO"])
    assert runner.invoke(app, ["data", "chips", "NVDA", "--model", "C"]).exit_code == 2
    assert runner.invoke(app, ["data", "chips", "NVDA", "--bins", "0"]).exit_code == 2
    assert runner.invoke(app, ["data", "chips", "NVDA", "--date", "1999-01-01"]).exit_code == 3
    assert "Less than 36 months" in runner.invoke(app, ["data", "chips", "NEWCO"]).output


def test_chips_both_models(fake, isolated_home):
    fake.shares_frame = pd.DataFrame(
        {"shares": [1e9], "source": ["history"]},
        index=pd.DatetimeIndex(["2015-01-02"], name="date"),
    )
    runner.invoke(app, ["data", "fetch", "NVDA"])
    r = runner.invoke(app, ["data", "chips", "NVDA", "--history", "2"])
    assert r.exit_code == 0, r.output
    assert "Model A" in r.output and "Model B" in r.output and "average cost" in r.output
    assert "Share counts start" not in r.output
    old = runner.invoke(app, ["data", "chips", "NVDA", "--model", "b", "--date", "2014-06-06"])
    assert "Model A" not in old.output and "Share counts start 2015-01-02" in old.output
    bad = runner.invoke(app, ["data", "chips", "NVDA", "--decay", "0"])
    assert bad.exit_code == 2


def test_chips_without_share_counts(fake):
    runner.invoke(app, ["data", "fetch", "NVDA"])
    both = runner.invoke(app, ["data", "chips", "NVDA"])
    assert both.exit_code == 0 and "Model B skipped" in both.output and "Model A" in both.output
    assert runner.invoke(app, ["data", "chips", "NVDA", "--model", "B"]).exit_code == 3


def test_info_for_missing_ticker(fake):
    r = runner.invoke(app, ["data", "info", "AAPL"])
    assert r.exit_code == 3


def test_placeholder_groups_and_config_show():
    assert "Not built yet" in runner.invoke(app, ["plan", "scan"]).output
    assert "M4" in runner.invoke(app, ["test", "backtest"]).output
    shown = runner.invoke(app, ["config", "show"])
    assert shown.exit_code == 0 and "watchlist" in shown.output


def test_bad_config_exits_2(tmp_path):
    cfg = tmp_path / "bad"
    cfg.mkdir()
    (cfg / "default.yaml").write_text("nonsense: 1\n")
    r = runner.invoke(app, ["--config-dir", str(cfg), "config", "show"])
    assert r.exit_code == 2
