import numpy as np

from screener.core.trade_sides import Quote, mark_sides, summarize


def test_marks_only_at_the_bid_or_ask():
    q = Quote(bid=100.00, ask=100.02, t=1000.0)
    px = [100.02, 100.03, 100.00, 99.99, 100.01]
    assert mark_sides(px, quote=q, now=1001.0).tolist() == [1, 1, -1, -1, 0]


def test_no_side_without_a_fresh_quote():
    q = Quote(bid=100.00, ask=100.02, t=1000.0)
    assert mark_sides([100.02, 100.00], quote=q, now=1010.0).tolist() == [0, 0]
    assert mark_sides([100.02, 100.00]).tolist() == [0, 0]


def test_dark_prints_never_get_a_side():
    q = Quote(bid=100.00, ask=100.02, t=1000.0)
    assert mark_sides([100.02, 100.02], dark=[False, True], quote=q, now=1000.5).tolist() == [1, 0]


def test_reported_side_is_used_as_given():
    assert mark_sides([50.0, 50.1], reported_side=[-1.0, np.nan]).tolist() == [-1, 0]


def test_summary_shares_add_up():
    s = summarize([100, 300, 200, 400], [1, -1, 0, 0], dark=[False, False, False, True])
    assert (s["buy"], s["sell"], s["net"]) == (100, 300, -200)
    assert s["buy_share"] == 0.25
    assert abs(s["marked"] + s["dark"] + s["between"] - 1.0) < 1e-12
