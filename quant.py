"""v3.6 quant tools: pairs (stat-arb z-scores) and a GARCH(1,1) volatility forecast.

Pairs: log(A) − β·log(B) on daily closes (β from a regression over ~120 days). Engle-Granger check: an ADF-style
t-stat on the spread (below about −3.4 = the spread has tended to come back; "cointegrated"). z = how stretched
today's spread is vs its last 60 days. Half-life = how many days a gap has typically taken to halve. Gaps often
close over days, so this is swing context more than an intraday trigger.

Volatility: GARCH(1,1) on daily returns, fitted by a small grid search (no extra libraries). Gives the forecast daily
move for the next session, compares it with realized and implied vol, and suggests a size factor (normal size ×
typical vol ÷ forecast vol, 0.5–1.5).
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

DEFAULT_PAIRS = [("NVDA", "SMH"), ("AMD", "NVDA"), ("MU", "SNDK"), ("META", "QQQ")]


def _closes(hub, sym, n=260):
    s = hub.get(sym, "1D")
    if s is None or len(s.df) < 40:
        return None
    c = s.df["close"].astype(float)
    c.index = c.index.tz_convert("America/New_York").normalize() if c.index.tz is not None else c.index.normalize()
    return c[~c.index.duplicated(keep="last")].iloc[-n:]


def _adf_t(x):
    """t-stat of ρ in Δx_t = c + ρ·x_{t-1} + γ·Δx_{t-1} + e (one lag)."""
    x = np.asarray(x, float)
    dx = np.diff(x)
    y = dx[1:]
    X = np.column_stack([np.ones(len(y)), x[1:-1], dx[:-1]])
    try:
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ b
        s2 = e @ e / max(len(y) - X.shape[1], 1)
        cov = s2 * np.linalg.inv(X.T @ X)
        return float(b[1] / math.sqrt(cov[1, 1]))
    except Exception:  # noqa: BLE001
        return np.nan


_PCACHE: dict = {}


def pair_stats(hub, a, b, live_a=None, live_b=None):
    """Cached for 60 s (Analyze refreshes often; the z-score barely moves in a minute)."""
    hit = _PCACHE.get((a, b))
    if hit and time.time() - hit[0] < 60:
        return hit[1]
    res = _pair_stats(hub, a, b, live_a, live_b)
    _PCACHE[(a, b)] = (time.time(), res)
    return res


def _pair_stats(hub, a, b, live_a=None, live_b=None):
    ca, cb = _closes(hub, a), _closes(hub, b)
    if ca is None or cb is None:
        return None
    df = pd.concat([ca, cb], axis=1, join="inner").dropna()
    if len(df) < 60:
        return None
    la, lb = np.log(df.iloc[:, 0].to_numpy()), np.log(df.iloc[:, 1].to_numpy())
    w = slice(-120, None)
    beta, alpha = np.polyfit(lb[w], la[w], 1)
    spread = la - (alpha + beta * lb)
    t = _adf_t(spread[w])
    sp60 = spread[-60:]
    mu, sd = float(sp60.mean()), float(sp60.std())
    pa = live_a if live_a and np.isfinite(live_a) else float(df.iloc[-1, 0])
    pb = live_b if live_b and np.isfinite(live_b) else float(df.iloc[-1, 1])
    now = math.log(pa) - (alpha + beta * math.log(pb))
    z = (now - mu) / sd if sd > 0 else np.nan
    s = spread[w]
    rho = np.polyfit(s[:-1], s[1:], 1)[0] if len(s) > 10 else np.nan
    hl = -math.log(2) / math.log(rho) if np.isfinite(rho) and 0 < rho < 1 else np.nan
    corr = float(np.corrcoef(np.diff(la)[-60:], np.diff(lb)[-60:])[0, 1])
    return dict(a=a, b=b, beta=float(beta), z=float(z), t=t, coint=bool(np.isfinite(t) and t < -3.4),
                half_life=float(hl), corr=corr)


def pair_text(p):
    if not p or not np.isfinite(p["z"]):
        return ""
    z = p["z"]
    who = (f"{p['a']} rich vs {p['b']}" if z > 0 else f"{p['a']} cheap vs {p['b']}")
    rel = ("tends to come back" if p["coint"] else "weak tie: may not come back")
    hl = f", half-life ~{p['half_life']:.0f} days" if np.isfinite(p["half_life"]) else ""
    return f"{p['a']}/{p['b']}: z {z:+.1f} ({who}); {rel}{hl}; corr {p['corr']:.2f}"


# --------------------------------------------------------------------------------------- volatility forecast
def garch(returns: np.ndarray):
    """GARCH(1,1) with variance targeting; grid-searched α, β. → (omega, alpha, beta, sigma2_next).
    v3.6.2: all grid points are run together as numpy vectors (same answer, ~40× faster)."""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    if len(r) < 120:
        return None
    r = r - r.mean()
    var = r.var()
    grid = [(a, b) for a in (0.02, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16)
            for b in (0.80, 0.84, 0.87, 0.90, 0.92, 0.94, 0.96) if a + b < 0.995]
    A = np.array([g[0] for g in grid])
    B = np.array([g[1] for g in grid])
    W = var * (1 - A - B)
    r2 = r * r
    S = np.empty((len(r), len(grid)))
    S[0] = var
    for i in range(1, len(r)):
        S[i] = W + A * r2[i - 1] + B * S[i - 1]
    ll = -0.5 * np.sum(np.log(S) + r2[:, None] / S, axis=0)
    j = int(np.argmax(ll))
    w, a, b = float(W[j]), float(A[j]), float(B[j])
    nxt = w + a * r2[-1] + b * S[-1, j]
    return w, a, b, nxt


_GCACHE: dict = {}


def vol_forecast(hub, sym, atm_iv=np.nan):
    """→ dict(day_pct, ann_pct, rv20_pct, iv_pct, size, word, note) or None.
    v3.6.1: the GARCH fit (the slow part) is done once per ticker per day and cached; the forecast itself is
    updated with the live price each call (same numbers, a fraction of the cost)."""
    c = _closes(hub, sym, 520)
    if c is None or len(c) < 130:
        return None
    r = np.diff(np.log(c.to_numpy()))
    day_key = pd.Timestamp.now(tz="America/New_York").date()
    hit = _GCACHE.get(sym)
    if hit is None or hit[0] != day_key:
        g = garch(r[:-1] if len(r) > 130 else r)      # fit on completed days; today's move enters below
        if g is None:
            return None
        hit = _GCACHE[sym] = (day_key, g[0], g[1], g[2])
    _d, w, a, b = hit
    rr = r - r.mean()
    s2 = np.empty(len(rr))
    s2[0] = rr.var()
    for i in range(1, len(rr)):
        s2[i] = w + a * rr[i - 1] ** 2 + b * s2[i - 1]
    nxt = w + a * rr[-1] ** 2 + b * s2[-1]
    yrs = 365 if "/" in sym else 252
    day = math.sqrt(nxt)
    ann = day * math.sqrt(yrs)
    rv20 = float(np.std(r[-20:]) * math.sqrt(yrs))
    typ = float(np.median(np.sqrt(s2[-252:])))
    size = float(np.clip(typ / day, 0.5, 1.5)) if day > 0 else 1.0
    ratio = day / typ if typ > 0 else 1.0
    word = "calm" if ratio < 0.8 else "normal" if ratio < 1.2 else "hot" if ratio < 1.6 else "storm"
    iv = atm_iv / 100 if atm_iv and np.isfinite(atm_iv) and atm_iv > 1 else atm_iv
    note = (f"Forecast move next session ±{day * 100:.2f}% (≈{ann * 100:.0f}% a year) vs realized 20-day "
            f"{rv20 * 100:.0f}%" + (f" and implied {iv * 100:.0f}%" if iv and np.isfinite(iv) else "")
            + f". Size ×{size:.2f} of normal" + (" (calmer than usual)" if size > 1.1 else
                                                    " (wilder than usual)" if size < 0.9 else ""))
    if iv and np.isfinite(iv):
        note += (". Options look cheap vs the forecast" if iv < 0.85 * ann else
                 ". Options look rich vs the forecast" if iv > 1.2 * ann else "")
    return dict(day_pct=day * 100, ann_pct=ann * 100, rv20_pct=rv20 * 100,
                iv_pct=(iv * 100 if iv and np.isfinite(iv) else np.nan), size=size, persistence=a + b, note=note,
                word=word, rich=("cheap" if iv and np.isfinite(iv) and iv < 0.85 * ann else
                                 "rich" if iv and np.isfinite(iv) and iv > 1.2 * ann else
                                 "fair" if iv and np.isfinite(iv) else ""))
