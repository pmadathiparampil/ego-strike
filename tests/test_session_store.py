from collections import deque
from types import SimpleNamespace

import pandas as pd

from screener.core import session_store as SS


def test_missed_trade_fill_writes_full_rows():
    day = pd.Timestamp("2026-12-30", tz="America/New_York").date()
    t0 = pd.Timestamp("2026-12-30 10:00", tz="America/New_York")
    hub = SimpleNamespace(footprint={}, flow_buckets={"SPY": deque(maxlen=360)}, big_notional=200_000.0,
                          _sess_bounds=lambda: (day, t0.timestamp() - 1800, t0.timestamp() + 21600))
    trades = [(t0 + pd.Timedelta(seconds=7 * i), 600 + 0.01 * (i % 5), 100.0, None) for i in range(40)]
    assert SS.apply_gap(hub, {"SPY": trades}, t0.timestamp() + 400) == 40
    assert {len(b) for b in hub.flow_buckets["SPY"]} == {11}
    sess = hub._sess_delta["SPY"]
    assert len(sess) == 11 and sess[4] == sess[5] == 0.0          # no bid/ask side is invented for missed trades
