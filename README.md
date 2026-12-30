# iplan: Investment Plan

A local Python app with two jobs:

- **Test** trading strategies on historical data: does a strategy have an edge, with which settings, and how would an account have done?
- **Plan** real trades: where can I buy now, and what should I adjust in what I already hold?

Strategies are plugins, so new ones can be added without touching the data, engine or reports. The first strategy, `chip_support`, buys pullbacks to a support level found from the chip distribution (where most shares last changed hands) when a weekly moving average sits at the same price and the trend is up (5-week MA > 10-week MA > 20-week MA).

US stocks only, free data from Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance). Everything runs on your own computer.

> Not financial advice. The app gives rule-based output from your own settings; decisions and orders stay with you. It never connects to a broker.

## Status

| Milestone | What | Status |
| --- | --- | --- |
| M1 Core | Settings, CLI skeleton, Yahoo data source, parquet cache, earnings dates, weekly bars, 3-year history rule | Done |
| M2 Indicators | Moving averages, chip model A (volume profile), peak finding | Done |
| M3 Chip model B | Turnover-decay chip model (like Tonghuashun 筹码分布) | Built; `--decay` not yet matched to Tonghuashun |
| M4 Engine | Strategy plugin contract, simulator, `chip_support` strategy, trade log | Done |
| M5 Plan scan | `iplan plan scan`: buy setups on the watchlist this week | Planned |
| M6 Backtest report | Random-entry baseline, metrics, DuckDB results store, HTML reports | Planned |
| M7 Sweep | Parameter grid, in-sample heatmap, out-of-sample check | Planned |
| M8 Portfolio replay | Capital, position sizing, equity curve | Planned |
| M9 Plan holdings | Check your positions against the rules | Planned |
| M10 Dashboard | Local web dashboard (FastAPI + htmx) | Planned |
| M11 Polish | Compare runs, rerun, performance | Planned |

## Setup

You need [uv](https://docs.astral.sh/uv/) (on macOS: `brew install uv`). uv installs Python 3.11 and every library into `.venv/` inside the project folder; nothing else on your system changes.

```bash
git clone https://github.com/HaopengSun/iplan.git
cd iplan
uv sync
```

## Usage

```bash
uv run iplan data fetch NVDA        # download and cache ~18 years of daily data
uv run iplan data fetch             # the whole watchlist plus its sector indexes (SOXX, QQQ)
uv run iplan data info NVDA         # what the cache holds for a ticker
uv run iplan data bars NVDA         # recent weekly bars with 5/10/20-week moving averages
uv run iplan data chips NVDA        # price peaks and support from the chip distribution
uv run iplan data chips NVDA --date 2023-10-27 --history 26   # a past week, plus 26 weeks of supports
uv run iplan data chips NVDA --model B --decay 1.5            # one model only, old chips fade faster
uv run iplan test backtest NVDA     # 16 variants of chip_support, plus a trade log (CSV) in reports/
uv run iplan test backtest NVDA --exit hold_trend --param model=B --param stop=0.05
uv run iplan config show            # the settings a run will use
uv run iplan --help                 # all commands
```

A backtest also needs the ticker's sector index in the cache (`SOXX` or `QQQ`); a plain `iplan data fetch` gets everything.

How the cache behaves:

- Data is stored as parquet files in `~/.iplan/cache/` (set `IPLAN_HOME` to move it).
- A second fetch after the same market close uses the cache with no network call.
- On a later day only the missing days are downloaded.
- A new stock split (which rescales old prices) triggers a full re-download automatically.
- `--force` re-downloads everything.

Prices are adjusted for splits but not dividends, so they match most charting apps.

## Configuration

- `configs/default.yaml`: watchlist and its sector index, cache location, the 3-year minimum history, data request limits. Unknown keys are an error, so typos are caught.
- `configs/strategies/chip_support.yaml`: the strategy's settings. `--param name=value` overrides one for a single run.
- `configs/holdings.example.yaml`: copy it to `configs/holdings.yaml` for your real positions (used from M9). That file is ignored by git, so your positions stay private.

## Project layout

```text
src/iplan/
├── settings.py          # loads and validates configs/default.yaml
├── cli/                 # the `iplan` commands (Typer): data, test, plan, config
├── workflows/test/
│   └── backtest.py      # one backtest from start to finish, and the trade log
├── strategies/          # when to buy and sell; each strategy is one folder
│   ├── base.py          # Strategy contract and @register
│   └── chip_support/    # strategy.py (the rules), params.py (the settings)
├── engine/              # carries the decisions out on historical prices
│   ├── types.py         # Setup, Order, Position, Trade
│   ├── context.py       # Context: only the data known at one weekly close
│   ├── entries.py       # Touch, Confirm
│   ├── exits.py         # HoldTrend, SellStrength, RTarget, TimeOnly
│   └── simulator.py     # find_setups(), simulate()
├── indicators/
│   ├── base.py          # indicator contract and compute()
│   ├── cache.py         # chip results in ~/.iplan/cache/indicators
│   ├── ma.py            # weekly moving averages
│   └── chips/           # price buckets, volume spreading, models A and B, peaks and support
└── core/
    ├── data/
    │   ├── source.py    # DataSource interface: any data provider must fit it
    │   ├── yfinance.py  # Yahoo Finance implementation (rate limit + retries)
    │   ├── cache.py     # parquet cache: full / tail / cached decisions
    │   └── shares.py    # share counts: split adjustment, bad-value clean-up
    ├── bars.py          # daily -> weekly (W-FRI) and monthly bars
    ├── events.py        # earnings-date helpers
    ├── universe.py      # 3-year history rule, backtest start adjustment
    ├── clock.py         # the one place that reads the time (New York)
    ├── io.py            # crash-safe file writes
    ├── errors.py        # error types and exit codes
    └── logging.py       # log file in ~/.iplan/logs
tests/                   # pytest: unit, contract (every strategy), integration, one live Yahoo check
```

## Adding a strategy

1. Create `src/iplan/strategies/<name>/` with a `StrategyParams` class and a class marked `@register` that has `versions`, `indicators`, `setup`, `entries` and `exits`. Copy `chip_support` as a start.
2. Import it in `strategies/__init__.py`.
3. Optionally add its settings in `configs/strategies/<name>.yaml`.
4. Run `uv run pytest tests/contract`: it checks every strategy for lookahead, repeatable results and sensible trades.

## Development

```bash
make test           # offline tests (no internet needed)
make test-network   # one live check against Yahoo Finance
make lint           # ruff lint + format check
make format         # auto-format
```

Tests use a fake data source and a fake clock, and never touch your real `~/.iplan` folder.

## Known limitations

- **Survivorship bias:** free data has no delisted stocks, so backtests lean optimistic.
- **Small samples:** 5 to 20 trades per ticker is noise. Trust results pooled across many tickers far more.
- **Losses can exceed 1R:** the stop acts on weekly closes and sells at the next open, so a fast fall costs more than the planned risk.
- **Chip estimates:** both chip models are approximations from price and volume, not real holder cost.
- **Yahoo data quality:** share-count history before about 2015 is often missing, and Yahoo occasionally has bad prints.
