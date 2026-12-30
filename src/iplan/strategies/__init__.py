"""Strategies: the rules that turn prices and indicators into buy and sell decisions.

Importing this package registers the built-in strategies ("chip_support").
"""

from iplan.strategies import chip_support as _chip_support  # noqa: F401
from iplan.strategies.base import Strategy, get, names, register

__all__ = ["Strategy", "get", "names", "register"]
