"""US stock market calendar (NYSE/Nasdaq): full-day holidays and 1:00 pm ET early closes.
Source: NYSE "Holidays & Trading Hours" (2025-2028). Extend the lists when NYSE publishes later years."""
from __future__ import annotations

import datetime as dt

import pandas as pd

ET = "America/New_York"

HOLIDAYS = {dt.date.fromisoformat(d) for d in (
    # 2025
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26", "2025-06-19",
    "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
    "2026-09-07", "2026-11-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05",
    "2027-09-06", "2027-11-25", "2027-12-24",
    # 2028
    "2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19", "2028-07-04", "2028-09-04",
    "2028-11-23", "2028-12-25",
)}
EARLY_CLOSE = {dt.date.fromisoformat(d) for d in (
    "2025-07-03", "2025-11-28", "2025-12-24",
    "2026-11-27", "2026-12-24",
    "2027-11-26",
    "2028-07-03", "2028-11-24",
)}
OPEN_MIN = 9 * 60 + 30


def is_trading_day(d: dt.date) -> bool:
    return d.weekday() < 5 and d not in HOLIDAYS


def close_min(d: dt.date) -> int:
    return 13 * 60 if d in EARLY_CLOSE else 16 * 60


_EARLY_DAYNUMS = None


def close_minutes(days) -> "np.ndarray":
    """Regular-session close (minutes after midnight ET) for each ET day number (from timeframes.et_parts):
    960 (4:00pm) normally, 780 (1:00pm) on early-close days like the day after Thanksgiving."""
    import numpy as np
    global _EARLY_DAYNUMS
    if _EARLY_DAYNUMS is None:
        epoch = dt.date(1970, 1, 1)
        _EARLY_DAYNUMS = np.array(sorted((d - epoch).days for d in EARLY_CLOSE), dtype="int64")
    days = np.asarray(days, dtype="int64")
    return np.where(np.isin(days, _EARLY_DAYNUMS), 13 * 60, 16 * 60)


def is_open(t: pd.Timestamp | None = None) -> bool:
    """Regular session open right now (or at t)?"""
    t = (t or pd.Timestamp.now(tz=ET)).tz_convert(ET)
    m = t.hour * 60 + t.minute
    return is_trading_day(t.date()) and OPEN_MIN <= m < close_min(t.date())


def next_trading_day(d: dt.date) -> dt.date:
    d += dt.timedelta(days=1)
    while not is_trading_day(d):
        d += dt.timedelta(days=1)
    return d
