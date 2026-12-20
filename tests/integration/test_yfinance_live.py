"""One live check against Yahoo Finance. Run with: make test-network"""

from __future__ import annotations

from datetime import date

import pytest

from iplan.core.data.yfinance import YFinanceSource

pytestmark = pytest.mark.network


def test_live_prices_are_split_adjusted_not_dividend_adjusted():
    src = YFinanceSource()
    df = src.daily("NVDA", date(2024, 6, 3), date(2024, 6, 14))
    assert list(df.columns) == ["open", "high", "low", "close", "volume", "split"]
    # NVDA split 10:1 on 2024-06-10; split-adjusted closes stay near $120 on both sides.
    assert df["close"].between(90, 150).all()
    assert df.loc["2024-06-10", "split"] == pytest.approx(10.0)
