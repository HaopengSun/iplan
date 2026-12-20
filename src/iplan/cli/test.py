"""`iplan test ...`: backtest, sweep, portfolio, compare (M4 onwards)."""

import typer

from iplan.cli.common import not_built

app = typer.Typer(no_args_is_help=True)


@app.command()
def backtest() -> None:
    """Backtest a strategy on one or more tickers."""
    not_built("M4 (engine) and M6 (report)")


@app.command()
def sweep() -> None:
    """Find settings that work on older data, then check them on recent data."""
    not_built("M7")


@app.command()
def portfolio() -> None:
    """Replay a variant on the whole watchlist with capital and sizing."""
    not_built("M8")


@app.command()
def compare() -> None:
    """Compare two stored runs side by side."""
    not_built("M11")
