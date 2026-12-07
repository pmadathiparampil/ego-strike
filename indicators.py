"""Indicator math. All functions take pandas Series/DataFrames and return
Series aligned to the input index. RSI and ATR use Wilder smoothing (the
same method TradingView and Webull use), so values should match closely."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .timeframes import ET, UTC


def ema(close: pd.Series, n: int) -> pd.Series:
    return close.ewm(span=n, adjust=False).mean()


def sma(close: pd.Series, n: int) -> pd.Series:
    return close.rolling(n, min_periods=n).mean()


def _rma(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder smoothing (same as ewm(alpha=1/n, adjust=False)), NaN for the first n-1 values."""
    return pd.Series(x).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy().copy()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    c = close.to_numpy(dtype=float)
    d = np.diff(c, prepend=np.nan)
    g = np.where(d > 0, d, 0.0)
    lo = np.where(d < 0, -d, 0.0)
    g[0] = lo[0] = np.nan        # first bar has no change
    gain, loss = _rma(g, n), _rma(lo, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(loss == 0, 100.0, 100 - 100 / (1 + gain / loss))
    out[np.isnan(gain)] = np.nan
    out[:1] = np.nan
    return pd.Series(out, index=close.index)


def _tr(df: pd.DataFrame) -> np.ndarray:
    h, l, c = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    return tr


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return pd.Series(_rma(_tr(df), n), index=df.index)


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    return mid - k * sd, mid, mid + k * sd


def session_mask(idx: pd.DatetimeIndex, include_extended: bool, crypto: bool) -> np.ndarray:
    """True for bars inside the session used for VWAP."""
    if crypto or include_extended:
        return np.ones(len(idx), dtype=bool)
    from .timeframes import et_parts
    from .market_calendar import close_minutes
    mins, days = et_parts(idx)
    return np.asarray((mins >= 570) & (mins < close_minutes(days)))  # 9:30 - 16:00 ET (1:00pm on half days)


def vwap_bands(df: pd.DataFrame, include_extended: bool = False, crypto: bool = False):
    """Session VWAP (resets each New York day) and its volume-weighted standard
    deviation. Returns (vwap, std) Series; NaN outside the session."""
    if df.empty:
        e = pd.Series(dtype=float)
        return e, e
    tp = (df["high"] + df["low"] + df["close"]) / 3
    v = df["volume"].where(session_mask(df.index, include_extended, crypto), 0.0)
    day = df.index.tz_convert(UTC if crypto else ET).date
    g_pv = (tp * v).groupby(day).cumsum()
    g_v = v.groupby(day).cumsum()
    g_pv2 = (tp * tp * v).groupby(day).cumsum()
    vw = g_pv / g_v.replace(0, np.nan)
    var = (g_pv2 / g_v.replace(0, np.nan)) - vw ** 2
    sd = np.sqrt(var.clip(lower=0))
    in_sess = pd.Series(session_mask(df.index, include_extended, crypto), index=df.index)
    return vw.where(in_sess), sd.where(in_sess)


def rvol_time_of_day(df5: pd.DataFrame, lookback: int = 20, tz=ET) -> float:
    """Relative volume: today's cumulative volume up to the current time of day,
    divided by the average cumulative volume at the same time of day over the
    previous `lookback` sessions. 1.0 = normal, 2.0 = twice normal."""
    if df5 is None or len(df5) < 50:
        return np.nan
    et = df5.index.tz_convert(tz)
    days = pd.Series(et.date, index=df5.index)
    mins = pd.Series(et.hour * 60 + et.minute, index=df5.index)
    today = days.iloc[-1]
    now_min = mins.iloc[-1]
    vol = df5["volume"]
    today_cum = vol[(days == today) & (mins <= now_min)].sum()
    prior_days = [d for d in pd.unique(days) if d != today][-lookback:]
    if not prior_days:
        return np.nan
    mask = days.isin(prior_days) & (mins <= now_min)
    per_day = vol[mask].groupby(days[mask]).sum()
    avg = per_day.reindex(prior_days).fillna(0).mean()
    return float(today_cum / avg) if avg > 0 else np.nan


def adx(df: pd.DataFrame, n: int = 14):
    """Wilder's ADX with +DI / -DI. Returns (adx, plus_di, minus_di) Series."""
    h, l = df["high"].to_numpy(dtype=float), df["low"].to_numpy(dtype=float)
    up = np.r_[np.nan, np.diff(h)]
    dn = np.r_[np.nan, -np.diff(l)]
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr_ = _rma(_tr(df), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = 100 * _rma(plus_dm, n) / atr_
        mdi = 100 * _rma(minus_dm, n) / atr_
        dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    dx = np.where(np.isfinite(dx), dx, np.nan)
    ax = pd.Series(dx).ewm(alpha=1 / n, adjust=False, min_periods=n, ignore_na=True).mean().to_numpy().copy()
    ax[np.isnan(dx)] = np.nan
    idx = df.index
    return pd.Series(ax, index=idx), pd.Series(pdi, index=idx), pd.Series(mdi, index=idx)


def regime(adx_v: float, pdi: float, mdi: float) -> tuple[str, int]:
    """('Range'|'Trend↑'|'Trend↓'|'Build↑'|'Build↓', direction) from ADX/DI."""
    if not np.isfinite(adx_v):
        return "", 0
    d = 1 if pdi >= mdi else -1
    arrow = "↑" if d > 0 else "↓"
    if adx_v < 20:
        return "Range", 0
    if adx_v < 25:
        return f"Build{arrow}", d
    return f"Trend{arrow}", d


def pivots(series: np.ndarray, k: int = 3, kind: str = "low") -> list[int]:
    """Indices that are the lowest (or highest) point within k bars on each side."""
    out = []
    n = len(series)
    for i in range(k, n - k):
        w = series[i - k:i + k + 1]
        v = series[i]
        if not np.isfinite(v):
            continue
        if kind == "low" and v == np.nanmin(w) and np.sum(w == v) == 1:
            out.append(i)
        elif kind == "high" and v == np.nanmax(w) and np.sum(w == v) == 1:
            out.append(i)
    return out


def divergence(df: pd.DataFrame, rsi_s: pd.Series, lookback: int = 60, k: int = 3,
               recent: int = 10) -> int:
    """+1 bullish divergence (price lower low, RSI higher low), -1 bearish
    (price higher high, RSI lower high), 0 none. Only counts if the second
    swing point is within the last `recent` bars."""
    if len(df) < 30:
        return 0
    d = df.iloc[-lookback:]
    r = rsi_s.iloc[-lookback:].to_numpy()
    lows, highs = d["low"].to_numpy(), d["high"].to_numpy()
    n = len(d)
    pl = pivots(lows, k, "low")
    if len(pl) >= 2:
        a, b = pl[-2], pl[-1]
        if n - 1 - b <= recent and lows[b] < lows[a] and np.isfinite(r[a]) and np.isfinite(r[b]) \
                and r[b] > r[a] + 2 and r[a] < 45:
            return 1
    ph = pivots(highs, k, "high")
    if len(ph) >= 2:
        a, b = ph[-2], ph[-1]
        if n - 1 - b <= recent and highs[b] > highs[a] and np.isfinite(r[a]) and np.isfinite(r[b]) \
                and r[b] < r[a] - 2 and r[a] > 55:
            return -1
    return 0


def bb_width(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.Series:
    lo, mid, hi = bollinger(close, n, k)
    return (hi - lo) / mid


def rth_view(df: pd.DataFrame, tf: str, crypto: bool) -> pd.DataFrame:
    """Candles used for stock intraday indicators (RSI, ADX, EMA distance, momentum):
    regular hours (9:30-16:00 ET), extended-hours candles with abnormally high volume,
    and — before today's open — today's premarket, so premarket movers still read live.
    Crypto and daily+ timeframes are returned unchanged."""
    steps = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}
    if crypto or tf not in steps or df is None or df.empty:
        return df
    from .timeframes import et_parts
    mins, days = et_parts(df.index)                 # fast ET minutes / day numbers
    from .market_calendar import close_minutes
    rth = (mins + steps[tf] > 570) & (mins < close_minutes(days))
    vol = df["volume"].to_numpy(dtype=float)
    keep = rth.copy()
    ext = ~rth
    if ext.sum() > 5 and rth.any():
        loud = ext & (vol >= 3 * max(np.median(vol[ext]), 1e-9)) & (vol >= 0.5 * np.median(vol[rth]))
        keep |= loud
    last_day, last_min = days[-1], mins[-1]
    if last_min < 570:                       # market not open yet today: include today's premarket
        keep |= (days == last_day) & (mins >= 240)
    out = df[keep]
    return out if len(out) >= 20 else df


def relative_sscore(stock: pd.DataFrame, bench: pd.DataFrame, window: int = 150, k: int = 12) -> float:
    """Relative stretch vs a sector ETF (the 'residual' idea from statistical-arbitrage research).

    1. Over the last `window` candles, estimate beta: how much the stock usually moves per 1% move
       in its ETF.
    2. Residual return = stock return − beta × ETF return (the part the sector does NOT explain).
    3. s-score = sum of the last `k` residual returns, divided by their normal size
       (std of residuals × sqrt(k)).
    −2 means the stock fell about two 'normal residual moves' more than its sector explains over the
    last k candles (relatively oversold); +2 means relatively overbought."""
    if stock is None or bench is None or len(stock) < 40 or len(bench) < 40:
        return np.nan
    j = pd.concat([stock["close"].rename("s"), bench["close"].rename("b")], axis=1, join="inner").dropna()
    if len(j) < 40:
        return np.nan
    j = j.iloc[-(window + 1):]
    r = np.log(j).diff().dropna()
    rs, rb = r["s"].to_numpy(), r["b"].to_numpy()
    vb = np.var(rb)
    if not np.isfinite(vb) or vb <= 0:
        return np.nan
    beta = float(np.cov(rs, rb, ddof=0)[0, 1] / vb)
    resid = rs - beta * rb
    sd = np.std(resid[:-k], ddof=1) if len(resid) > k + 20 else np.std(resid, ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        return np.nan
    return float(resid[-k:].sum() / (sd * np.sqrt(k)))
