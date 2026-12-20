"""`iplan plan ...`: scan and holdings (M5, M9)."""

import typer

from iplan.cli.common import not_built

app = typer.Typer(no_args_is_help=True)


@app.command()
def scan() -> None:
    """List tickers with a buy setup at the latest weekly close."""
    not_built("M5")


@app.command()
def holdings() -> None:
    """Check your positions in configs/holdings.yaml against the rules."""
    not_built("M9")
