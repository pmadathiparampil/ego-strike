"""Timeframe definitions and candle bucketing.

Every candle is keyed by its START time, stored as a UTC timestamp.
Buckets are computed in New York time so daily / monthly / yearly candles
line up with the US market calendar, and 4h candles cover
00-04, 04-08, 08-12, 12-16, 16-20, 20-24 ET (the 4am-8pm extended
session is exactly four 4h candles).
"""
from __future__ import annotations

from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")


def day_tz(symbol: str):
    """Stocks: days run midnight-to-midnight New York time. Crypto trades 24/7 and the
    crypto world (Coinbase, TradingView) starts its day at midnight UTC."""
    return UTC if "/" in symbol else ET

# Order shown on the chart buttons
TIMEFRAMES = ["1s", "5s", "15s", "30s", "1m", "5m", "15m", "1h", "4h", "1D", "1M", "1Y"]

INTRADAY_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240}
# Seconds candles: no provider has them as bars, so they are built from trades
# (a short backfill of recent trades when the chart opens, then the live feed).
SECONDS = {"1s": 1, "5s": 5, "15s": 15, "30s": 30}
BACKFILL_MINUTES = {"1s": 10, "5s": 20, "15s": 30, "30s": 30}
MAX_SECOND_BARS = 30000

# Timeframes the data provider is asked for directly.
NATIVE = ["1m", "5m", "15m", "1h", "1D", "1M"]
# Timeframes built by resampling another one: target -> source
DERIVED = {"4h": "1h", "1Y": "1M"}

# How much history to request (calendar days) for each native timeframe
HISTORY_DAYS = {
    "1m": 5,
    "5m": 32,       # v4.0.1: back to 32 at start-up (60 slowed start-up); older loads when you scroll back
    "15m": 45,
    "1h": 150,
    "1D": 520,      # v4.0.1: back to 520 at start-up (12 years for every ticker made start-up hang);
                    # scroll a daily chart to its left edge and the older years load for that ticker only
    "1M": 365 * 12,
}

# Timeframes the scanner needs loaded at startup
SCANNER_TFS = ["1m", "5m", "15m", "1h", "1D"]   # 1h: Week trend


def is_intraday(tf: str) -> bool:
    return tf in INTRADAY_MINUTES or tf in SECONDS


def tf_seconds(tf: str) -> int:
    """Candle length in seconds for intraday timeframes (0 for daily and up)."""
    if tf in SECONDS:
        return SECONDS[tf]
    return INTRADAY_MINUTES.get(tf, 0) * 60


def bucket(ts: pd.Timestamp, tf: str, tz=ET) -> pd.Timestamp:
    """Return the UTC start time of the candle that `ts` belongs to (days/4h aligned to `tz`)."""
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    if tf in SECONDS:                       # no time-zone math needed below one minute
        n = SECONDS[tf]
        return ts.tz_convert("UTC").floor(f"{n}s")
    et = ts.tz_convert(tz)
    if tf in INTRADAY_MINUTES:
        # v5.5: done on absolute time, not with .replace() on New York time — on the day clocks fall back, 1:00–1:59
        # AM happens twice and .replace() raised "Cannot infer dst time from …" (it stopped backtests spanning Nov 1
        # whenever a 24/7 ticker like BTC/USD had candles in that hour)
        n = INTRADAY_MINUTES[tf]
        if n < 60:
            back = pd.Timedelta(minutes=et.minute % n, seconds=et.second, microseconds=et.microsecond,
                                nanoseconds=et.nanosecond)
        else:
            back = pd.Timedelta(hours=et.hour % (n // 60), minutes=et.minute, seconds=et.second,
                                microseconds=et.microsecond, nanoseconds=et.nanosecond)
        return ts.tz_convert("UTC") - back
    elif tf == "1D":
        et = et.normalize()
    elif tf == "1M":
        et = et.replace(day=1).normalize()
    elif tf == "1Y":
        et = et.replace(month=1, day=1).normalize()
    else:
        raise ValueError(f"unknown timeframe {tf}")
    return et.tz_convert("UTC")


def et_ts(x, tz=ET) -> pd.Timestamp:
    """v5.5.1: a stored New York clock time -> a real time, safe on clock-change days. On the fall-back day
    1:00-1:59 AM happens twice (taken as the first one); on the spring-forward day 2:00-2:59 doesn't exist (moved
    forward). Plain pd.Timestamp(x, tz=ET) raised "Cannot infer dst time" there and stopped backtest scoring."""
    t = pd.Timestamp(x)
    if t.tzinfo is not None:
        return t.tz_convert(tz)
    return t.tz_localize(tz, ambiguous=True, nonexistent="shift_forward")


def bucket_index(idx: pd.DatetimeIndex, tf: str, tz=ET) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([bucket(t, tf, tz) for t in idx])


OHLCV = ["open", "high", "low", "close", "volume"]


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], tz="UTC"), dtype=float)


def resample(df: pd.DataFrame, tf: str, tz=ET) -> pd.DataFrame:
    """Aggregate candles into a larger timeframe using our bucketing rules."""
    if df is None or df.empty:
        return empty_frame()
    keys = bucket_index(df.index, tf, tz)
    g = df.groupby(keys, sort=True)
    out = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "volume": g["volume"].sum(),
    })
    for c in ("buy", "sell"):
        if c in df.columns:
            out[c] = g[c].sum()
    out.index = pd.DatetimeIndex(out.index).tz_convert("UTC")
    return out


def normalize(df: pd.DataFrame, tf: str, tz=ET) -> pd.DataFrame:
    """Clean provider data: float OHLCV, UTC index, aligned to our buckets."""
    if df is None or df.empty:
        return empty_frame()
    df = df[OHLCV].astype(float).copy()
    idx = pd.DatetimeIndex(df.index)
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if tf in ("1D", "1M", "1Y", "4h"):
        # provider stamps can differ from ours (e.g. midnight UTC vs midnight ET)
        df = resample(df, tf, tz)
    return df


# ---------- fast New York local time for whole arrays (pandas' tz conversion is slow on long histories) ----------
_DST = None


def _dst_bounds():
    """UTC instants (ns) where US daylight saving starts / ends, 2000–2040."""
    global _DST
    if _DST is None:
        import numpy as _np
        starts, ends = [], []
        for y in range(2000, 2041):
            mar = pd.Timestamp(year=y, month=3, day=1)
            second_sun = mar + pd.Timedelta(days=(6 - mar.weekday()) % 7 + 7)          # 2nd Sunday of March
            nov = pd.Timestamp(year=y, month=11, day=1)
            first_sun = nov + pd.Timedelta(days=(6 - nov.weekday()) % 7)                # 1st Sunday of November
            starts.append((second_sun + pd.Timedelta(hours=7)).value)                  # 2:00 EST = 07:00 UTC
            ends.append((first_sun + pd.Timedelta(hours=6)).value)                     # 2:00 EDT = 06:00 UTC
        _DST = (_np.array(starts, dtype="int64"), _np.array(ends, dtype="int64"))
    return _DST


_ETP_CACHE: dict = {}


def et_parts(index):
    """(minutes since midnight ET, day number in ET) for a UTC DatetimeIndex — same as converting to
    America/New_York, but fast. v7.8: the same candles are converted again and again by the chart, levels and
    indicators every refresh (a freeze-log regular), so recent answers are kept (keyed on the length, the first and
    last time and a sample of the times in between; copies are returned, so callers can't change the cache)."""
    import numpy as _np
    ns = pd.DatetimeIndex(index).as_unit("ns").asi8
    n = len(ns)
    if n >= 256:
        step = max(1, n // 128)
        key = (n, int(ns[0]), int(ns[-1]), int(ns[::step].sum()))
        hit = _ETP_CACHE.get(key)
        if hit is not None:
            return hit[0].copy(), hit[1].copy()
        mins, day = _et_parts_raw(ns)
        try:                                    # several threads use this: a lost cache entry is harmless
            if len(_ETP_CACHE) >= 96:
                _ETP_CACHE.pop(next(iter(_ETP_CACHE)), None)
            _ETP_CACHE[key] = (mins, day)
        except (RuntimeError, StopIteration):
            pass
        return mins.copy(), day.copy()
    return _et_parts_raw(ns)


def _et_parts_raw(ns):
    import numpy as _np
    st, en = _dst_bounds()
    i = _np.searchsorted(st, ns, side="right") - 1
    j = _np.searchsorted(en, ns, side="right") - 1
    last_start = _np.where(i >= 0, st[_np.clip(i, 0, None)], _np.iinfo("int64").min)
    last_end = _np.where(j >= 0, en[_np.clip(j, 0, None)], _np.iinfo("int64").min)
    dst = last_start > last_end                 # most recent switch was "summer time starts"
    off = _np.where(dst, -4 * 3600 * 10**9, -5 * 3600 * 10**9)
    local = ns + off
    day = local // (86400 * 10**9)
    mins = (local - day * 86400 * 10**9) // (60 * 10**9)
    return mins.astype("int64"), day.astype("int64")
