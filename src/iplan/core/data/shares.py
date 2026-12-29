"""Share-count helpers used by chip model B (M3).

Volume from Yahoo is split-adjusted, but share counts are as reported, so a
share count from before a split must be multiplied by that split's ratio before
volume / shares gives a meaningful turnover.
"""

from __future__ import annotations

import pandas as pd


def split_adjust_shares(shares: pd.DataFrame, splits: pd.Series) -> pd.DataFrame:
    """Put as-reported share counts on the same split-adjusted basis as volume.

    A count dated strictly before a split date is multiplied by that split's ratio.
    Splits compound: a count before two 2:1 splits is multiplied by 4.
    """
    if shares.empty or splits is None or len(splits) == 0:
        return shares.copy()
    out = shares.copy()
    factor = pd.Series(1.0, index=out.index)
    for split_date, ratio in splits.items():
        if ratio and ratio > 0:
            factor[out.index < split_date] *= float(ratio)
    out["shares"] = out["shares"] * factor
    return out


def clean_shares(shares: pd.DataFrame) -> pd.DataFrame:
    """Ignore single wrong reports: each count becomes the median of the last 3 reports.

    Yahoo sometimes has one bad value, for example a post-split count dated before
    the split. Only past reports are used, so a real change shows up one report late.
    """
    out = shares.sort_index()
    out = out[~out.index.duplicated(keep="last")].copy()
    if out.empty:
        return out
    # Repeat the first report, so the median always has 3 values.
    first = out["shares"].iloc[[0, 0]]
    out["shares"] = pd.concat([first, out["shares"]]).rolling(3).median().to_numpy()[2:]
    return out


def shares_daily(shares: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Align share counts to trading days.

    Forward-fills between reports. Days before the first report are back-filled
    with the earliest known value and flagged in the "backfilled" column, so the
    report can say which years used an assumed share count.
    """
    if shares.empty:
        raise ValueError("no share-count data to align")
    s = shares["shares"].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    aligned = s.reindex(s.index.union(index)).ffill().reindex(index)
    backfilled = aligned.isna()
    aligned = aligned.fillna(float(s.iloc[0]))
    return pd.DataFrame({"shares": aligned, "backfilled": backfilled}, index=index)
