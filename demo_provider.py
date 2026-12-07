"""Fake data so the app can be opened and tested without API keys.
Prices are random walks — NOT real market data."""
from __future__ import annotations

import random
import threading
import time
import zlib

import numpy as np
import pandas as pd

from ..core.timeframes import INTRADAY_MINUTES, bucket, day_tz, normalize
from .base import NewsCallback, NewsItem, Provider, StatusCallback, TradeCallback

FAKE_NEWS = ["{s} shares move after analyst updates price target", "{s} announces new AI partnership",
             "Options traders pile into {s} ahead of earnings", "{s} downgraded to Neutral at Example Securities",
             "{s} raises full-year guidance", "Report: {s} in talks over data-center deal"]

BARS = {"1m": 2400, "5m": 2400, "15m": 1500, "1h": 1500, "1D": 400, "1M": 120}
STEP = {"1m": pd.Timedelta(minutes=1), "5m": pd.Timedelta(minutes=5), "15m": pd.Timedelta(minutes=15),
        "1h": pd.Timedelta(hours=1), "1D": pd.Timedelta(days=1), "1M": pd.Timedelta(days=30)}
VOL = {"1m": 0.0012, "5m": 0.0025, "15m": 0.004, "1h": 0.007, "1D": 0.022, "1M": 0.09}


def _seed(symbol: str) -> int:
    return zlib.crc32(symbol.encode())


def base_price(symbol: str) -> float:
    if symbol.startswith("BTC"):
        return 95000.0
    return round(10 + (_seed(symbol) % 4900) / 10, 2)


class DemoProvider(Provider):
    name = "DEMO DATA (not real)"

    def __init__(self):
        self.prices: dict[str, float] = {}
        self._stop = threading.Event()

    def get_history(self, symbol: str, tf: str) -> pd.DataFrame:
        rng = np.random.default_rng(_seed(symbol + tf))
        n, vol = BARS[tf], VOL[tf]
        end_price = self.prices.setdefault(symbol, base_price(symbol))
        rets = rng.normal(0, vol, n)
        rets += np.sin(np.linspace(0, 12, n)) * vol * 0.3      # some swings
        closes = np.exp(np.cumsum(rets))
        closes *= end_price / closes[-1]
        opens = np.r_[closes[0], closes[:-1]]
        spread = np.abs(rng.normal(0, vol * 0.6, n)) * closes
        highs = np.maximum(opens, closes) + spread
        lows = np.minimum(opens, closes) - spread
        volume = rng.lognormal(10, 0.6, n) * (1 + 3 * (rng.random(n) > 0.97))

        now = pd.Timestamp.now(tz="UTC")
        last = bucket(now, tf, day_tz(symbol)) if tf in INTRADAY_MINUTES or tf in ("1D", "1M") else now
        idx = pd.DatetimeIndex([last - STEP[tf] * i for i in range(n)][::-1])
        df = pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": volume}, index=idx)
        return normalize(df, tf, day_tz(symbol))

    def get_overnight_bars(self, symbols, start):
        """Demo overnight candles: a quiet random walk from 8pm ET up to now (stocks only)."""
        out = {}
        end = pd.Timestamp.now(tz="UTC").floor("1min")
        start = pd.Timestamp(start).tz_convert("UTC")
        for s in symbols:
            if "/" in s or end <= start:
                continue
            idx = pd.date_range(start, min(end, start + pd.Timedelta(hours=8)), freq="1min", inclusive="left")
            if not len(idx):
                continue
            rng = np.random.default_rng(_seed(s + "night"))
            p = self.prices.get(s, base_price(s)) * np.exp(np.cumsum(rng.normal(0, 0.0004, len(idx))))
            o = np.r_[p[0], p[:-1]]
            df = pd.DataFrame({"open": o, "high": np.maximum(o, p) * 1.0003, "low": np.minimum(o, p) * 0.9997,
                               "close": p, "volume": rng.lognormal(6, 0.7, len(idx))}, index=idx)
            out[s] = normalize(df, "1m", day_tz(s))
        return out

    def get_bars(self, symbol, tf, start, end):
        """Synthetic candles for a date range (demo backtests only — NOT real data). Built from one 1-minute
        random walk per ticker so every timeframe agrees."""
        key = (symbol, str(end)[:10])
        cache = self.__dict__.setdefault("_bt_cache", {})
        if key not in cache:                    # one walk per ticker (same for every timeframe), sliced below
            e = pd.Timestamp(end).floor("1min")
            idx = pd.date_range(e - pd.Timedelta(days=600), e, freq="1min", tz="UTC")
            et = idx.tz_convert("America/New_York")
            m = et.hour * 60 + et.minute
            if "/" not in symbol:                                   # stocks: 4:00–20:00 ET, weekdays
                keep = (et.weekday < 5) & (m >= 240) & (m < 1200)
                idx, m = idx[keep], m[keep]
            rng = np.random.default_rng(_seed(symbol + "bt"))
            n = len(idx)
            rth = (m >= 570) & (m < 960)
            vol = np.where(rth, 0.0011, 0.0004)
            r = rng.normal(0, 1, n) * vol + np.sin(np.arange(n) / 3000) * 0.00012
            c = base_price(symbol) * 0.8 * np.exp(np.cumsum(r))
            o = np.r_[c[0], c[:-1]]
            sp = np.abs(rng.normal(0, 1, n)) * vol * 0.6 * c
            v = rng.lognormal(8, 0.7, n) * np.where(rth, 6, 1)
            cache[key] = pd.DataFrame({"open": o, "high": np.maximum(o, c) + sp, "low": np.minimum(o, c) - sp,
                                       "close": c, "volume": v}, index=idx)
        m1 = cache[key]
        m1 = m1[m1.index >= pd.Timestamp(start)]
        if tf == "1m":
            return normalize(m1, tf, day_tz(symbol))
        from ..core.timeframes import resample
        return normalize(resample(m1, tf, day_tz(symbol)), tf, day_tz(symbol))

    def get_recent_trades(self, symbol: str, minutes: int) -> list[tuple]:
        rng = np.random.default_rng(_seed(symbol + "trades"))
        n = minutes * 60 * 3
        now = pd.Timestamp.now(tz="UTC")
        p = self.prices.setdefault(symbol, base_price(symbol))
        path = p * np.exp(np.cumsum(rng.normal(0, 0.0002, n)))[::-1]
        ts = [now - pd.Timedelta(seconds=minutes * 60 * (1 - i / n)) for i in range(n)]
        return [(t, round(float(x), 2), float(rng.integers(1, 400)), None) for t, x in zip(ts, path)]

    def set_quote_symbols(self, symbols, on_quote):
        """Fake best bid/ask around the last price (demo only)."""
        self._qsyms = [s for s in symbols if "/" not in s]
        if getattr(self, "_qthread", None) is None:
            import threading

            def run():
                while True:
                    for s in list(self._qsyms):
                        p = self.prices.get(s)
                        if p:
                            spr = max(0.01, p * 0.0002)
                            on_quote(s, pd.Timestamp.now(tz="UTC"), p - spr / 2, 300, p + spr / 2, 300)
                    time.sleep(0.3)
            self._qthread = threading.Thread(target=run, daemon=True)
            self._qthread.start()

    def get_book(self, symbol, depth=25):
        p = self.prices.get(symbol, base_price(symbol))
        rng = np.random.default_rng()
        step = p * 0.00005
        bids = [(p - step * (i + 1), float(rng.uniform(0.01, 3))) for i in range(depth)]
        asks = [(p + step * (i + 1), float(rng.uniform(0.01, 3))) for i in range(depth)]
        return bids, asks

    def get_movers(self, top=20):
        rng = np.random.default_rng()
        names = ["ABCD", "QRST", "MNOP", "WXYZ", "LMNO", "EFGH", "IJKL", "TUVW", "ZYXW", "PQRS", "HIJK", "DEFG"]
        g = [dict(symbol=n, price=round(float(rng.uniform(3, 200)), 2), change=round(float(rng.uniform(5, 60)), 1))
             for n in names[:top]]
        lo = [dict(symbol=n + "L", price=round(float(rng.uniform(3, 200)), 2), change=-round(float(rng.uniform(5, 40)), 1))
              for n in names[:top]]
        act = [dict(symbol=n, price=round(float(rng.uniform(3, 900)), 2), volume=int(rng.integers(1e6, 9e7)),
                    change=round(float(rng.normal(0, 3)), 2)) for n in ("NVDA", "TSLA", "AAPL", "AMD", "PLTR", "SPY")]
        return {"gainers": sorted(g, key=lambda d: -d["change"]), "losers": sorted(lo, key=lambda d: d["change"]),
                "actives": act}

    def add_symbols(self, symbols: list[str]) -> None:
        for s in symbols:
            self.prices.setdefault(s, base_price(s))
            if s not in self._symbols:
                self._symbols.append(s)

    def start_stream(self, symbols: list[str], on_trade: TradeCallback, on_status: StatusCallback) -> None:
        self._symbols = []
        self.add_symbols(symbols)

        def loop():
            while not self._stop.is_set():
                now = pd.Timestamp.now(tz="UTC")
                syms = list(self._symbols)
                for s in random.sample(syms, k=max(1, len(syms) // 2)):
                    p = self.prices[s] * (1 + random.gauss(0, 0.0004))
                    self.prices[s] = p
                    on_trade(s, now, round(p, 2), float(random.randint(1, 400)))
                time.sleep(0.05)

        threading.Thread(target=loop, daemon=True).start()
        on_status("DEMO DATA — random prices. Add Alpaca keys to .env for real data.")

    def get_news(self, symbols, hours=24):
        now = pd.Timestamp.now(tz="UTC")
        rnd = random.Random(1)
        return [NewsItem(i, now - pd.Timedelta(minutes=rnd.randint(1, hours * 60)),
                         "[DEMO] " + rnd.choice(FAKE_NEWS).format(s=s), [s], "demo")
                for i, s in enumerate(rnd.choices(symbols, k=25))]

    def get_general_news(self, hours=36, limit=50):
        now = pd.Timestamp.now(tz="America/New_York")
        heads = ["[DEMO] Treasury yields climb ahead of CPI report", "[DEMO] Fed officials signal patience on rate cuts",
                 "[DEMO] 10-year auction draws weak demand", "[DEMO] Jobless claims edge lower",
                 "[DEMO] Chipmakers rally on AI demand"]
        return [NewsItem(90000 + i, now - pd.Timedelta(minutes=40 * i + 5), h, [], "demo") for i, h in enumerate(heads)]

    def start_news(self, on_news: NewsCallback, on_status: StatusCallback) -> None:
        def loop():
            i = 10_000
            while not self._stop.is_set():
                time.sleep(random.uniform(8, 20))
                s = random.choice(self._symbols)
                i += 1
                on_news(NewsItem(i, pd.Timestamp.now(tz="UTC"),
                                 "[DEMO] " + random.choice(FAKE_NEWS).format(s=s), [s], "demo"))
        threading.Thread(target=loop, daemon=True).start()

    def reconnect(self, kind="all") -> None:
        pass

    def stop(self) -> None:
        self._stop.set()
