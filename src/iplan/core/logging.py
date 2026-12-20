"""Logging: a rotating file in ~/.iplan/logs plus warnings (or debug) in the terminal."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from rich.logging import RichHandler

_FILE_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(logs_dir: Path, verbose: bool = False) -> None:
    root = logging.getLogger("iplan")
    if getattr(root, "_iplan_configured", False):
        return
    root.setLevel(logging.DEBUG)

    logs_dir.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        logs_dir / "iplan.log", maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(_FILE_FORMAT))
    root.addHandler(file_handler)

    console = RichHandler(show_path=False, rich_tracebacks=verbose)
    console.setLevel(logging.DEBUG if verbose else logging.WARNING)
    root.addHandler(console)

    # yfinance is chatty; keep its own messages to real problems.
    logging.getLogger("yfinance").setLevel(logging.ERROR)
    root._iplan_configured = True  # type: ignore[attr-defined]
