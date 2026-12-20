"""The one place iplan reads the wall clock, so tests can replace it.

Market dates are US/Eastern trading days.
"""

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
# A little after the 16:00 close, so Yahoo has published the final daily bar.
MARKET_CLOSE = time(16, 30)


def now_et() -> datetime:
    return datetime.now(ET)


def today_et() -> date:
    return now_et().date()
