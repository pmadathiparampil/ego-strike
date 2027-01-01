import math
from collections import deque
from types import SimpleNamespace

from screener.core import flow_box as FB

DAY, OPEN, CLOSE = "2026-12-30", 1_000_000.0, 1_023_400.0


def hub_with(buy, sell, buckets=()):
    sess = {"SPY": [DAY, 0, 0, OPEN, buy, sell, 0.0, buy + sell, 0.0, 0.0, {16667: buy - sell}]}
    return SimpleNamespace(_sess_bounds=lambda: (DAY, OPEN, CLOSE), _sess_delta=sess,
                           flow_buckets={"SPY": deque(buckets)}, big_prints={})


def test_today_row_uses_bid_ask_totals():
    r = FB.read(hub_with(60_000, 40_000), "SPY", now=OPEN + 3600)
    label, share, net = r["rows"][0]
    assert label == "Today" and math.isclose(share, 0.6) and net == 20_000
    assert r["live"]


def test_thin_window_gives_no_percentage():
    r = FB.read(hub_with(5_000, 4_000), "SPY", now=OPEN + 3600)
    assert r["rows"][0][1] == -1.0


def test_windows_read_the_bid_ask_columns_of_the_buckets():
    t = OPEN + 3600
    b = [t - 60, 0, 0, 0, 0, 500.0, 500.0, 0, 0, 30_000.0, 10_000.0]      # 11 fields: [9] buy, [10] sell
    r = FB.read(hub_with(60_000, 40_000, [b]), "SPY", now=t)
    lab, share, net = r["rows"][1]
    assert lab == "30 min" and math.isclose(share, 0.75) and net == 20_000


def test_index_symbols_use_the_etf():
    assert FB.flow_symbol("SPX") == "SPY"
