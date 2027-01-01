import numpy as np

from screener.options import bs


def test_put_call_parity():
    S, K, T, iv, r = 100.0, 105.0, 30 / 365, 0.25, 0.04
    c = float(bs.price(S, K, T, iv, True, r))
    p = float(bs.price(S, K, T, iv, False, r))
    assert abs((c - p) - (S - K * np.exp(-r * T))) < 1e-6


def test_implied_vol_round_trip():
    px = float(bs.price(100.0, 100.0, 10 / 365, 0.32, True))
    assert abs(float(bs.implied_vol(px, 100.0, 100.0, 10 / 365, True)) - 0.32) < 1e-3


def test_greek_signs():
    d_c, g, _, _ = bs.greeks(100.0, 100.0, 7 / 365, 0.2, True)
    d_p, _, _, _ = bs.greeks(100.0, 100.0, 7 / 365, 0.2, False)
    assert 0 < float(d_c) < 1 and -1 < float(d_p) < 0 and float(g) > 0
