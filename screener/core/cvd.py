"""Session cumulative volume delta (CVD), v3.3.1.

A running total of buying minus selling volume since today's open, estimated from 1-minute candles: each candle's
volume is split by where it closed in its range (close at the high = all buying, at the low = all selling, in the
middle = even). This is the standard estimate when every trade isn't classified (the Order flow window's Flow map
line is the trade-by-trade version for the ticker you have open).

How it's read: compare it with price.
  · Price and CVD rising together  = buyers in control.
  · Price at a new session high but CVD below its own high = buyers fading (bearish divergence ▼).
  · Price at a new session low but CVD above its own low   = sellers being absorbed (bullish divergence ▲).
Context, not a signal: logged with every alert so the backtests can judge it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import indicators as ind


@dataclass
class CVDRead:
    pct: float = np.nan        # session buy − sell as % of session volume (−100 … +100)
    total: float = np.nan      # session buy − sell volume (shares)
    div: int = 0               # +1 bullish divergence, −1 bearish divergence, 0 none
    note: str = ""

    def tag(self) -> str:
        if not np.isfinite(self.pct):
            return "—"
        return f"{self.pct:+.0f}%" + (" ▲div" if self.div > 0 else " ▼div" if self.div < 0 else "")


def bar_delta(df: pd.DataFrame) -> np.ndarray:
    """Estimated buy − sell volume per candle from the close's position in the candle's range."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    v = df["volume"].to_numpy(float)
    rng = h - l
    clv = np.where(rng > 0, (2 * c - h - l) / np.where(rng > 0, rng, 1), 0.0)
    return np.nan_to_num(clv * v)


def session_slice(df: pd.DataFrame, crypto: bool = False) -> pd.DataFrame:
    """Today's regular session (crypto: the last 24 hours)."""
    if df is None or df.empty:
        return df
    if crypto:
        return df[df.index >= df.index[-1] - pd.Timedelta(hours=24)]
    from .timeframes import et_parts
    mins, days = et_parts(df.index)
    last_day = days[-1]
    m = np.asarray((days == last_day)) & ind.session_mask(df.index, False, False)
    return df[m]


def series(df1m: pd.DataFrame, crypto: bool = False) -> pd.Series:
    """Running session CVD, indexed like the session's candles."""
    s = session_slice(df1m, crypto)
    if s is None or s.empty:
        return pd.Series(dtype=float)
    return pd.Series(np.cumsum(bar_delta(s)), index=s.index)


def read(df1m: pd.DataFrame, crypto: bool = False, look: int = 15) -> CVDRead:
    R = CVDRead()
    s = session_slice(df1m, crypto)
    if s is None or len(s) < 10:
        return R
    d = bar_delta(s)
    cvd = np.cumsum(d)
    vol = float(np.nansum(s["volume"].to_numpy(float)))
    R.total = float(cvd[-1])
    R.pct = 100.0 * R.total / vol if vol > 0 else np.nan
    # divergence: a new session extreme in the last `look` candles that CVD did not confirm
    if len(s) > look + 10:
        hi, lo = s["high"].to_numpy(float), s["low"].to_numpy(float)
        prev_hi, prev_lo = np.nanmax(hi[:-look]), np.nanmin(lo[:-look])
        prev_cmax, prev_cmin = np.nanmax(cvd[:-look]), np.nanmin(cvd[:-look])
        if np.nanmax(hi[-look:]) > prev_hi and np.nanmax(cvd[-look:]) < prev_cmax:
            R.div, R.note = -1, "new session high, but buying (CVD) below its earlier high: buyers fading"
        elif np.nanmin(lo[-look:]) < prev_lo and np.nanmin(cvd[-look:]) > prev_cmin:
            R.div, R.note = 1, "new session low, but selling (CVD) above its earlier low: sellers being absorbed"
    return R
