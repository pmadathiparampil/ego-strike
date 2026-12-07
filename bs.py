"""Black-Scholes greeks, vectorised with numpy (no scipy needed).

Used to recompute gamma at hypothetical prices (zero-gamma level) and for vanna/charm,
which the data feed does not provide. Rates/dividends are small for these purposes.
"""
from __future__ import annotations

import numpy as np

R = 0.04          # risk-free rate (annual)
_SQ2 = np.sqrt(2.0)
_INV_SQ2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _erf(x):
    # Abramowitz & Stegun 7.1.26 (max error 1.5e-7)
    s = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t \
        * np.exp(-x * x)
    return s * y


def ncdf(x):
    return 0.5 * (1.0 + _erf(np.asarray(x, float) / _SQ2))


def npdf(x):
    x = np.asarray(x, float)
    return _INV_SQ2PI * np.exp(-0.5 * x * x)


def _d1d2(S, K, T, iv, r=R):
    S, K, T, iv = (np.asarray(a, float) for a in (S, K, T, iv))
    T = np.maximum(T, 1.0 / (365 * 24))          # at least one hour left
    iv = np.maximum(iv, 0.01)
    vt = iv * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * iv * iv) * T) / vt
    return d1, d1 - vt, T, iv, vt


def greeks(S, K, T, iv, is_call, r=R):
    """Arrays of delta, gamma, vanna (dDelta/dIV per 1.00 IV), charm (dDelta per day)."""
    d1, d2, T, iv, vt = _d1d2(S, K, T, iv, r)
    pdf = npdf(d1)
    is_call = np.asarray(is_call, bool)
    delta = np.where(is_call, ncdf(d1), ncdf(d1) - 1.0)
    gamma = pdf / (np.asarray(S, float) * vt)
    vanna = -pdf * d2 / iv
    charm = -pdf * (2 * r * T - d2 * vt) / (2 * T * vt) / 365.0
    return delta, gamma, vanna, charm


def gamma_only(S, K, T, iv, r=R):
    d1, _, T, iv, vt = _d1d2(S, K, T, iv, r)
    return npdf(d1) / (np.asarray(S, float) * vt)


def price(S, K, T, iv, is_call, r=R):
    d1, d2, T, iv, _ = _d1d2(S, K, T, iv, r)
    S, K = np.asarray(S, float), np.asarray(K, float)
    disc = np.exp(-r * T)
    call = S * ncdf(d1) - K * disc * ncdf(d2)
    put = K * disc * ncdf(-d2) - S * ncdf(-d1)
    return np.where(np.asarray(is_call, bool), call, put)


def implied_vol(px, S, K, T, is_call, r=R, lo=0.01, hi=5.0):
    """IV that reproduces option price `px` (bisection). NaN if the price is outside what any vol can give."""
    if not (px > 0) or not (T > 0) or not (S > 0):
        return float("nan")
    f = lambda v: float(price(S, K, T, v, is_call, r)) - px  # noqa: E731
    a, b = f(lo), f(hi)
    if a > 0 or b < 0:
        return float("nan")
    for _ in range(60):
        m = (lo + hi) / 2
        if f(m) > 0:
            hi = m
        else:
            lo = m
    return (lo + hi) / 2
