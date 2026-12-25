"""Backtest: replay past candles through the SAME scanner / action / signal code the app runs live.

How it works
- Past candles (1m, 5m, 15m, 1h, 1D) are downloaded once and cached in  backtest_data/ .
- Every 5 minutes of regular trading hours the replay builds a "snapshot" of what the live app would have
  had at that moment: only candles that had closed, plus the still-forming candle of each timeframe built
  from the 1-minute bars so far. Nothing after that moment is visible (no look-ahead).
- The real scanner runs on that snapshot; buy/sell actions are logged when they change (same 30-minute
  de-duplication as live) and stretch / ▲▼⚠ signal / zone-entry alerts with the same rules as live.
- Afterwards every signal is scored with the live scoring code (returns at each horizon, stop/target first,
  R, best/worst move), minus a slippage cost.

Limits: no options data (no historical gamma / open interest / unusual activity), no news, no tick-level
order flow, regular hours only. Results are a guide, not a guarantee.
"""
from __future__ import annotations

import os
import pickle
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from dataclasses import dataclass, field
from pathlib import Path

import logging
import numpy as np
import pandas as pd

from . import actions as act_base
from . import clock
from . import market_calendar as cal
from .timeframes import HISTORY_DAYS, INTRADAY_MINUTES, SCANNER_TFS, bucket, day_tz

ET = "America/New_York"
OHLCV = ["open", "high", "low", "close", "volume"]
COLS = OHLCV + ["buy", "sell"]           # buy/sell = close-location estimate, as live uses for history candles
WARMUP_DAYS = {"1m": 7, "5m": 40, "15m": 50, "1h": 160, "1D": 560}


@dataclass
class Settings:
    symbols: list
    start: pd.Timestamp                 # first trading day replayed (ET date)
    end: pd.Timestamp                   # last trading day replayed
    step_min: int = 5
    slippage_bp: float = 3.0            # per side
    cost_contract: float = 0.0          # v6.1.3: $ per option contract, round trip (0 = use slippage_bp)
    tape: bool = False                  # v6.3: also download the trade tape (5-second buckets) and replay it
    delta: float = 0.5                  # v6.1.3: the contract's delta, to turn $ per contract into a % of price
    horizons: list = field(default_factory=lambda: ["1m", "5m", "15m", "1h", "4h", "1d", "5d"])
    trend_horizon: str = "swing"
    windows: list = field(default_factory=list)   # v3.2: [] = all day; "morning" (9:30–11:30) / "last" (3–4pm)


# ---------------------------------------------------------------------------------------------- data
def cache_path(data_dir: Path, symbol: str, tf: str) -> Path:
    return Path(data_dir) / f"{symbol.replace('/', '-')}_{tf}.pkl"


MACRO_TFS = ("1m", "1D")       # the bond ETFs only need these (daily trend + today's move)


def read_cache(p: Path):
    """v3.7: the candle cache is stored compressed (.pkl.gz, several times smaller). Old plain .pkl files still
    load, and are compressed the first time they're read. Reading marks a file as recently used."""
    import gzip
    import os
    p = Path(p)
    gz = p.with_name(p.name + ".gz")
    if gz.exists():
        with gzip.open(gz, "rb") as f:
            obj = pickle.load(f)
        try:
            os.utime(gz)
        except OSError:
            pass
        return obj
    with open(p, "rb") as f:
        obj = pickle.load(f)
    try:
        write_cache(p, obj)
    except Exception:  # noqa: BLE001
        pass
    return obj


def write_cache(p: Path, obj):
    import gzip
    p = Path(p)
    gz = p.with_name(p.name + ".gz")
    tmp = gz.with_name(gz.name + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=3) as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(gz)
    if p.exists():
        p.unlink()


def cache_exists(p: Path) -> bool:
    p = Path(p)
    return p.exists() or p.with_name(p.name + ".gz").exists()


def cleanup_cache(data_dir: Path, days: int = 30) -> int:
    """Delete cached candle files not used for `days` days (they re-download if a backtest needs them)."""
    import time as _t
    n = 0
    cut = _t.time() - days * 86400
    for f in Path(data_dir).glob("*.pkl*"):
        try:
            if f.stat().st_mtime < cut:
                f.unlink()
                n += 1
        except OSError:
            pass
    return n


def download(provider, symbols, start, end, data_dir: Path, progress=None, log=None, extra=()):
    """Fetch (or reuse cached) candles for each symbol/timeframe, with warm-up history before `start`."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        cleanup_cache(data_dir, 30)
    except Exception:  # noqa: BLE001
        pass
    end_ts = pd.Timestamp(end).tz_localize(ET) + pd.Timedelta(days=12)        # room to score 5d after the end
    end_ts = min(end_ts, pd.Timestamp.now(tz=ET))
    jobs = [(s, tf) for s in symbols for tf in SCANNER_TFS] + [(s, tf) for s in extra for tf in MACRO_TFS]
    stop_file = (getattr(download, "_stop", None) or "")
    for i, (s, tf) in enumerate(jobs):
        if stop_file and os.path.exists(stop_file):           # v5.7: Stop works while downloading too
            raise RuntimeError("stopped by you (finished weeks are kept: Run again to continue)")
        need_from = pd.Timestamp(start).tz_localize(ET) - pd.Timedelta(days=WARMUP_DAYS[tf])
        p = cache_path(data_dir, s, tf)
        df = None
        if cache_exists(p):
            try:
                meta, df = read_cache(p)
                # v4.1: a run that reaches today needs fresh candles (a cache from this morning isn't enough)
                tol = (pd.Timedelta(minutes=10) if end_ts >= pd.Timestamp.now(tz=ET) - pd.Timedelta(hours=20)
                       else pd.Timedelta(hours=12))
                if not (meta["from"] <= need_from and meta["to"] >= end_ts - tol):
                    df = None
            except Exception:  # noqa: BLE001
                df = None
        if df is None:
            if log:
                log(f"Downloading {s} {tf}…")
            df = provider.get_bars(s, tf, need_from.tz_convert("UTC"), end_ts.tz_convert("UTC"))
            write_cache(p, ({"from": need_from, "to": end_ts}, df))
        if progress:
            progress(i + 1, len(jobs))
    return True


def load(data_dir: Path, symbols, extra=()) -> dict:
    out = {}
    for s in symbols:
        for tf in SCANNER_TFS:
            out[(s, tf)] = read_cache(cache_path(data_dir, s, tf))[1]
    for s in extra:                          # macro ETFs: optional (a failed download just leaves macro blank)
        for tf in MACRO_TFS:
            try:
                out[(s, tf)] = read_cache(cache_path(data_dir, s, tf))[1]
            except Exception:  # noqa: BLE001
                pass
    return out


def _trim(data: dict, days) -> dict:
    """v3.1.1: a worker only keeps the candles its own days can see (their look-back history + the days), not the
    whole downloaded range. Same results, a fraction of the memory per worker."""
    if not days:
        return data
    d0 = pd.Timestamp(min(days)).tz_localize("UTC")
    d1 = pd.Timestamp(max(days)).tz_localize("UTC") + pd.Timedelta(days=2)
    out = {}
    for (s, tf), df in data.items():
        if df is None or not len(df) or tf == "1D":
            out[(s, tf)] = df
            continue
        lo = d0 - pd.Timedelta(days=HISTORY_DAYS.get(tf, 60) + 5)
        out[(s, tf)] = df[(df.index >= lo) & (df.index < d1)].copy()
    return out


def _mem_log(horizons):
    """A SignalLog kept in memory only (its file path never exists, so nothing is read or written)."""
    from .signals import SignalLog
    return SignalLog(Path(os.path.join(os.path.dirname(__file__), "__no_such_file__.csv")), horizons)


# ---------------------------------------------------------------------------------------------- replay
class _Frame:
    __slots__ = ("df",)

    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)


class ReplayHub:
    """Looks like the live data hub to the scanner, but only shows candles up to the simulated time."""

    def __init__(self, data: dict):
        from .bars import estimate_split
        self.data = data
        self.arr = {}
        for k, df in data.items():
            df = estimate_split(df[OHLCV]) if len(df) else df.assign(buy=[], sell=[])
            self.arr[k] = (pd.DatetimeIndex(df.index).as_unit("ns").asi8, df[COLS].to_numpy(float))   # ns
        self.symbols = sorted({s for s, _ in data})
        self.t = None
        self._cache = {}
        self.last_price, self.recv_time, self.fund, self.latest_news = {}, {}, {}, {}

    def at(self, t: pd.Timestamp):
        self.t = t
        self._cache.clear()
        ns = t.value
        for s in self.symbols:
            idx, v = self.arr[(s, "1m")]
            i = np.searchsorted(idx, ns - 60_000_000_000, side="right")       # 1m bars closed by t
            if i:
                self.last_price[s] = float(v[i - 1, 3])
            self.recv_time[s] = t.timestamp()

    def market_cap(self, symbol):
        return float("nan")

    def get(self, symbol, tf):
        key = (symbol, tf)
        if key in self._cache:
            return self._cache[key]
        if key not in self.arr:
            return None
        t = self.t
        idx, v = self.arr[key]
        tz = day_tz(symbol)
        dur = pd.Timedelta(minutes=INTRADAY_MINUTES[tf]) if tf in INTRADAY_MINUTES else pd.Timedelta(days=1)
        lo = np.searchsorted(idx, (t - pd.Timedelta(days=HISTORY_DAYS[tf] + 2)).value, side="left")
        if tf == "1D":
            hi = np.searchsorted(idx, bucket(t, "1D", tz).value, side="left")          # days before today
        else:
            hi = np.searchsorted(idx, (t - dur).value, side="right")                    # closed candles
        times, vals = idx[lo:hi], v[lo:hi]
        # the still-forming candle, built from the 1-minute bars so far
        if tf != "1m":
            b = bucket(t - pd.Timedelta(minutes=1), tf, tz)
            if not len(times) or b.value > times[-1]:
                i1, v1 = self.arr[(symbol, "1m")]
                a = np.searchsorted(i1, b.value, side="left")
                z = np.searchsorted(i1, (t - pd.Timedelta(minutes=1)).value, side="right")
                if z > a:
                    seg = v1[a:z]
                    row = np.array([[seg[0, 0], seg[:, 1].max(), seg[:, 2].min(), seg[-1, 3], seg[:, 4].sum(),
                                     seg[:, 5].sum(), seg[:, 6].sum()]])
                    times = np.r_[times, b.value]
                    vals = np.vstack([vals, row]) if len(vals) else row
        df = pd.DataFrame(vals.reshape(-1, len(COLS)), columns=COLS,
                          index=pd.DatetimeIndex(times.astype("datetime64[ns]"), tz="UTC"))
        fr = _Frame(df)
        self._cache[key] = fr
        return fr


MIXED = 0             # step_min 0 = "mixed": every 5 min until 11:40 ET, then every 15 min
MIXED_UNTIL = 700     # 11:40 ET


WINDOWS = {"morning": (570, 690), "last": (900, 960)}     # ET minutes: 9:30–11:30, 3:00–4:00


def _custom_window(w) -> tuple[int, int]:
    """v6.1.3: a custom window written 'HH:MM-HH:MM' (ET), e.g. '10:00-13:30'. Bad text = no window."""
    try:
        a, b = str(w).split("-")
        lo = int(a.split(":")[0]) * 60 + int(a.split(":")[1])
        hi = int(b.split(":")[0]) * 60 + int(b.split(":")[1])
        return (lo, hi) if 570 <= lo < hi <= 960 else (0, 0)
    except Exception:  # noqa: BLE001
        return (0, 0)


def _steps(day, step_min, windows=()):
    """Replay times for one trading day (regular hours): 9:35, 9:40, … the close.
    v3.2 windows: only the chosen windows are scanned (every step_min; "mixed" = every 5 min inside them)."""
    if windows:
        base = _steps(day, step_min or 5)
        cm = cal.close_min(day)
        keep = []
        for t in base:
            mm = t.hour * 60 + t.minute
            for w in windows:
                lo, hi = WINDOWS.get(w) or _custom_window(w)
                hi = min(hi, cm)
                if lo < mm <= hi:
                    keep.append(t)
                    break
        return keep
    open_ = pd.Timestamp(day).tz_localize(ET) + pd.Timedelta(minutes=570)
    close = pd.Timestamp(day).tz_localize(ET) + pd.Timedelta(minutes=cal.close_min(day))
    if step_min == MIXED:
        mid = pd.Timestamp(day).tz_localize(ET) + pd.Timedelta(minutes=MIXED_UNTIL)
        early = list(pd.date_range(open_ + pd.Timedelta(minutes=5), min(mid, close), freq="5min"))
        late = list(pd.date_range(mid + pd.Timedelta(minutes=15), close, freq="15min")) if mid < close else []
        return [t for t in early + late if t <= close - pd.Timedelta(minutes=5)]
    # last step 5 minutes before the close: nothing can be traded at the closing bell
    return [t for t in pd.date_range(open_ + pd.Timedelta(minutes=step_min), close, freq=f"{step_min}min")
            if t <= close - pd.Timedelta(minutes=5)]


def _crypto_steps(day, step_min):
    """Crypto trades 24/7: every step through the whole (New York) calendar day."""
    step_min = step_min or 15
    start = pd.Timestamp(day).tz_localize(ET)
    return list(pd.date_range(start + pd.Timedelta(minutes=step_min), start + pd.Timedelta(days=1),
                              freq=f"{step_min}min"))


def calendar_days(start, end):
    d, out = pd.Timestamp(start).date(), []
    while d <= pd.Timestamp(end).date():
        out.append(d)
        d += pd.Timedelta(days=1)
    return out


def trading_days(start, end):
    d, out = pd.Timestamp(start).date(), []
    while d <= pd.Timestamp(end).date():
        if cal.is_trading_day(d):
            out.append(d)
        d += pd.Timedelta(days=1)
    return out


class _Alerts:
    """Same stretch / ▲▼⚠ / zone-entry alert rules as the live AlertManager (simulated clock)."""

    def __init__(self, cfg):
        from .zone_alerts import ZoneAlerter
        self.cfg = cfg
        self.prev, self.last = {}, {}
        self.zones = ZoneAlerter(float(cfg.get("zone_alert_min_strength", 5)),
                                 float(cfg.get("zone_alert_cooldown_min", 60)) * 60)

    def check(self, rows, log):
        thr = float(self.cfg.get("alert_score", 65))
        cool = float(self.cfg.get("alert_cooldown_min", 15)) * 60
        direction = self.cfg.get("alerts_direction", "both")
        now = clock.time()
        t = clock.now(ET)
        for r in rows:
            zr = getattr(r, "zones", None)
            if zr is not None and self.cfg.get("zone_alerts", True):
                za = self.zones.check(r.symbol, zr, r.last, now)
                if za is not None:
                    log.log_alert(dict(time=t, symbol=r.symbol, kind="zone", **za), r, None)
            for side in {"oversold": [1], "overbought": [-1]}.get(direction, [1, -1]):
                score = r.os_i if side > 0 else r.ob_i
                sig = r.sig_os_i if side > 0 else r.sig_ob_i
                k = (r.symbol, side)
                prev = self.prev.get(k)
                self.prev[k] = (score, sig)
                if prev is None:
                    continue
                p_score, p_sig = prev
                what = None
                if p_score < thr <= score:
                    what = f"{'oversold' if side > 0 else 'overbought'}, Stretch {(-score if side > 0 else score):+.0f}"
                if sig and sig != p_sig and sig[0] in "▲▼⚠":
                    what = f"{sig}" + (f" · {what}" if what else "")
                if what and now - self.last.get(k, 0) > cool:
                    self.last[k] = now
                    log.log_alert(dict(time=t, symbol=r.symbol, side=side, kind="stretch", text=what, price=r.last),
                                  r, None)


def _throttled(fn, every=1.0):
    """v6.3.5: call fn at most once a second (progress lines)."""
    last = [0.0]

    def g(*a, **k):
        now = time.time()
        if now - last[0] >= every:
            last[0] = now
            fn(*a, **k)
    return g


def _prog_write(path, done, total):
    if not path:
        return
    try:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write(f"{done} {total}")
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001
        pass


def run_chunk(data_dir, symbols, context_syms, groups, cfg, days, horizons, step_min, trend_horizon,
              compare=True, stop_file=None, macro_syms=(), prog_file=None):
    """Replay a run of trading days in one worker process. Returns the logged signals (not yet scored).
    compare: also log the buy/sell actions the baseline (v12.3: without the v3 filters) would have given at the same moments."""
    from . import scanner
    from . import macro as macro_mod
    data = _trim(load(data_dir, list(symbols) + list(context_syms), extra=macro_syms), days)
    hub = ReplayHub(data)
    tape_view = None
    if cfg.get("bt_tape") and (Path(data_dir) / "tape").exists():   # v6.3: tape history (5-second buckets)
        from . import tape_hist as _TH
        tape_view = _TH.TapeView(Path(data_dir) / "tape")
        hub.flow_buckets = tape_view
    macro_t = None
    cfg = dict(cfg, _options_fn=None, zone_refresh_s=0)
    from . import market as _mk                     # v3.9: previous-close VIX term structure (vix_ts_d), no live
    _mk.LIVE.clear()
    _mk._HIST = dict(cfg.get("vix_ts_hist") or {})
    from . import plan as _pl
    _pl.CRYPTO_15M_VOTE = bool(cfg.get("crypto_15m_vote", False))
    log = _mem_log(horizons)
    olds = {nm: _mem_log(horizons) for nm in act_base.SHADOWS} if compare else {}   # v6.1: one log per rule set
    alerts = _Alerts(cfg)
    from .v35 import ArmedTracker                  # v3.5: armed setups, triggered on 1-minute closes
    armed = ArmedTracker() if cfg.get("armed_alerts", True) else None
    trig_rows: dict = {}
    keep = set(symbols)
    # crypto replays 24/7; stocks only in regular hours. Outside them only the crypto groups are scanned.
    crypto_groups = [dict(g, symbols=[s for s in g["symbols"] if "/" in s]) for g in groups]
    crypto_groups = [g for g in crypto_groups if g["symbols"]]
    has_crypto = bool(crypto_groups)
    has_stocks = any("/" not in s for s in symbols)
    scanner._ZONE_CACHE.clear()
    scanner.COMPARE_OLD = compare
    from . import zones as _Zb, context as _cxb, plan as _plb, v35 as _v35b       # v3.7.2: fresh state per run
    _Zb.BOOK.z.clear()
    _Zb.BOOK.events.clear()
    _Zb.BOOK.flow.clear()
    from . import breakouts as _BOr
    _BOr.TRACK = _BOr.Tracker()
    from . import signal_levels as _SLb            # v4.1: fresh combination memory per run
    _SLb.reset()
    _cxb._CACHE.clear()
    _v35b.EGO_HIST.clear()
    _plb.TREND_CTX.clear()
    plan_last: dict = {}
    t0 = time.time()
    n = 0
    errors: dict = {}
    try:
        plans = {}                                            # v6.3.5: every day's moments first, for progress
        for d in days:
            ss = (_steps(d, step_min, tuple(cfg.get("bt_windows") or ()))
                  if (has_stocks and cal.is_trading_day(d)) else [])
            plans[d] = (ss, sorted(set(ss) | (set(_crypto_steps(d, step_min)) if has_crypto else set())))
        p_total, p_done, p_t = max(1, sum(len(v[1]) for v in plans.values())), 0, 0.0
        _prog_write(prog_file, 0, p_total)
        for d in days:
            if stop_file and os.path.exists(stop_file):
                break
            stock_steps, plan = plans[d]
            in_rth = set(stock_steps)
            for k_step, t in enumerate(plan):
                p_done += 1
                if prog_file and time.time() - p_t >= 1.0:
                    p_t = time.time()
                    _prog_write(prog_file, p_done, p_total)
                if stop_file and k_step % 30 == 29 and os.path.exists(stop_file):
                    break                                     # v5.7: Stop is checked every ~30 steps, not per day
                try:                                          # v5.5.1: one bad moment is skipped, not fatal
                    tu = t.tz_convert("UTC")
                    clock.set_sim(tu)
                    hub.at(tu)
                    if tape_view is not None:
                        tape_view.t = tu
                    if macro_syms and (macro_t is None or tu - macro_t >= pd.Timedelta(minutes=15)):
                        try:
                            macro_mod.CURRENT = macro_mod.compute(hub, [])     # watch-only, logged with signals
                        except Exception:  # noqa: BLE001
                            macro_mod.CURRENT = macro_mod.MacroRead()
                        macro_t = tu
                    rows = scanner.compute_all(hub, groups if t in in_rth else crypto_groups, cfg)
                    mine = [r for r in rows if r.symbol in keep]
                    for r in mine:
                        for note in r.notes:
                            if note.startswith(("error", "action error")):
                                errors[note[:120]] = errors.get(note[:120], 0) + 1
                    for r in mine:                            # v3.7.2: today / week / month for the log
                        try:
                            _plb.trend_context(hub, r.symbol)
                        except Exception:  # noqa: BLE001
                            pass
                    try:                                         # v6.2: heat from candles (no tape / options in backtests)
                        from . import heat as _heat
                        _heat.apply(mine, hub, None, now=t.tz_convert('UTC').timestamp() if t.tzinfo else t.timestamp())
                    except Exception:  # noqa: BLE001
                        pass
                    log.consider(mine, hub, trend_horizon, None)
                    alerts.check(mine, log)
                    # v3.7.2: zone book events (held / broken / retest failed / reclaimed / forming), graded as live
                    try:
                        by = {r.symbol: r for r in mine}
                        for e in _Zb.BOOK.pop():
                            rr_ = by.get(e["symbol"])
                            if rr_ is None or e["stage"] == "entering":
                                continue
                            g_, why_ = _Zb.grade_event(hub, rr_, e) if e["stage"] in ("held", "retest_failed") \
                                else ("", [])
                            k0 = len(log.rows)
                            log.log_alert(dict(time=t, symbol=e["symbol"], kind="zone", side=int(e.get("side") or 0),
                                               text=e["text"], stage=e["stage"], price=e.get("price"),
                                               stop=e.get("stop", np.nan), target=e.get("target", np.nan)), rr_, None)
                            for row_ in log.rows[k0:]:
                                row_["confidence"] = g_
                                row_["stage"] = e["stage"]
                                row_["followup"] = "; ".join(why_)[:200]
                    except Exception as ex:  # noqa: BLE001
                        errors[f"zones: {ex}"[:120]] = errors.get(f"zones: {ex}"[:120], 0) + 1
                    try:                                          # v3.9: breakouts (forming / held / failed)
                        from . import breakouts as _BOb
                        for e in _BOb.TRACK.pop():
                            rr_ = by.get(e["symbol"])
                            if rr_ is None:
                                continue
                            k0 = len(log.rows)
                            log.log_alert(dict(time=t, symbol=e["symbol"], kind="breakout",
                                               side=int(e.get("side") or 0), text=e["text"], stage=e["stage"],
                                               price=e.get("price"), stop=e.get("stop", np.nan),
                                               target=e.get("target", np.nan)), rr_, None)
                            for row_ in log.rows[k0:]:
                                row_["confidence"] = e.get("grade", "")
                                row_["stage"] = e["stage"]
                                row_["followup"] = "; ".join(e.get("why") or [])[:200]
                    except Exception as ex:  # noqa: BLE001
                        errors[f"breakouts: {ex}"[:120]] = errors.get(f"breakouts: {ex}"[:120], 0) + 1
                    try:                                          # v4.4: rising leaders and prior-day level approaches
                        for rr_ in by.values():
                            for e in getattr(rr_, "v44_events", None) or []:
                                log.log_alert(dict(time=t, symbol=rr_.symbol, kind=e["kind"], text=e["text"],
                                                   side=int(e.get("side") or 0), price=e.get("price"),
                                                   stop=e.get("stop", np.nan), target=e.get("target", np.nan),
                                                   hold_min=e.get("hold_min"), level_name=e.get("level", ""),
                                                   level_price=e.get("level_price", np.nan)), rr_, None)
                    except Exception as ex:  # noqa: BLE001
                        errors[f"v4.4: {ex}"[:120]] = errors.get(f"v4.4: {ex}"[:120], 0) + 1
                    try:                                          # v5.5: BOUNCE ✓ / REJECT ✓
                        for rr_ in by.values():
                            for e in getattr(rr_, "v55_events", None) or []:
                                k0 = len(log.rows)
                                log.log_alert(dict(time=t, symbol=rr_.symbol, kind=e["kind"], text=e["text"],
                                                   side=int(e.get("side") or 0), price=e.get("price"),
                                                   stop=e.get("stop", np.nan), target=e.get("target", np.nan),
                                                   hold_min=e.get("hold_min"), level_name=e.get("level", ""),
                                                   level_price=e.get("level_price", np.nan)), rr_, None)
                                for row_ in log.rows[k0:]:
                                    row_["confidence"] = "High" if e.get("score", 0) >= 4 else "Medium"
                    except Exception as ex:  # noqa: BLE001
                        errors[f"v5.5: {ex}"[:120]] = errors.get(f"v5.5: {ex}"[:120], 0) + 1
                    # v3.7.2: recommended action, logged when its lean / grade changes (≥ 15 min apart)
                    try:
                        for r in mine:
                            p_ = _plb.recommend(hub, r)
                            if not p_:
                                continue
                            key_ = (p_["lean"], p_["grade"])
                            prev_ = plan_last.get(r.symbol)
                            if prev_ is not None and (prev_[0] == key_ or (tu - prev_[1]).total_seconds() < 900):
                                continue
                            plan_last[r.symbol] = (key_, tu)
                            if prev_ is None and not int(p_["lean"] or 0):
                                continue                          # v6.4: a leaning first read is logged too
                            log._add(ts=t, symbol=r.symbol, asset="crypto" if "/" in r.symbol else "stock",
                                     mode="intraday", source="plan", signal=f"PLAN {p_['lean_txt']} ·{p_['grade']}"[:80],
                                     side=int(p_["lean"]), confidence=p_["grade"], entry=r.last,
                                     action=p_["play"][:200], **log._context(r, "intraday", None))
                    except Exception as ex:  # noqa: BLE001
                        errors[f"plan: {ex}"[:120]] = errors.get(f"plan: {ex}"[:120], 0) + 1
                    if armed is not None:
                        try:
                            closes, c5s = {}, {}
                            for r in mine:
                                s1 = hub.get(r.symbol, "1m")
                                if s1 is not None and len(s1.df) >= 4:
                                    closes[r.symbol] = s1.df["close"].iloc[-4:].tolist()
                                s5 = hub.get(r.symbol, "5m")             # v3.7.2: last completed 5-minute close
                                if s5 is not None and len(s5.df) >= 2:
                                    c5s[r.symbol] = float(s5.df["close"].iloc[-2])
                            for e in armed.update(mine, closes, tu.timestamp(), None, c5s):
                                key = (e["symbol"], e["name"])
                                if e["stage"] == "triggered":
                                    rr_ = next((x for x in mine if x.symbol == e["symbol"]), None)
                                    row = log._add(ts=t, symbol=e["symbol"], asset="crypto" if "/" in e["symbol"]
                                                   else "stock", mode="intraday", source="alert",
                                                   signal=f"⚡ crossing {e['name']}", side=int(e["side"]),
                                                   confidence="", entry=e["price"],
                                                   **{**(log._context(rr_, "intraday", None) if rr_ is not None
                                                         else {}), "stage": "triggered", "ego": round(e["ego"], 1)})
                                    trig_rows[key] = row
                                elif e["stage"] in ("confirmed", "failed") and key in trig_rows:
                                    trig_rows.pop(key)["stage"] = e["stage"]
                        except Exception as ex:  # noqa: BLE001
                            errors[f"armed: {ex}"[:120]] = errors.get(f"armed: {ex}"[:120], 0) + 1
                    if olds:                                 # v6.1: same moment under v3.1.1 / v3.2 (actions only)
                        held_ = [(r, r.act_i, r.late) for r in mine]
                        try:
                            for nm, lg in olds.items():
                                for r, _a, _l in held_:
                                    sh = (r.act_shadow or {}).get(nm)
                                    r.act_i = sh if sh is not None else _a
                                    r.late = r.late_old if r.act_i_old is not None else _l
                                k0 = len(lg.rows)
                                lg.consider(mine, hub, trend_horizon, None)
                                for row in lg.rows[k0:]:
                                    row["logic"] = nm
                                    for c in ("squeeze", "base_bars", "tests", "higher_lows", "base_buy_pct",
                                              "vol_dryup", "bo_vol"):
                                        row[c] = np.nan
                        finally:
                            for r, _a, _l in held_:
                                r.act_i, r.late = _a, _l
                except Exception as ex:  # noqa: BLE001
                    k_ = f"skipped {d} {t.strftime('%H:%M')} ({type(ex).__name__}: {ex})"[:120]
                    k_ = k_ if len(errors) < 200 else f"skipped moments ({type(ex).__name__})"
                    errors[k_] = errors.get(k_, 0) + 1
                    clock.set_sim(None)
                    continue
                n += 1
    finally:
        clock.set_sim(None)
        scanner.COMPARE_OLD = False
    rows = log.rows + [r for lg in olds.values() for r in lg.rows if r.get("mode") == "intraday"]
    return rows, n, time.time() - t0, errors


# ---------------------------------------------------------------------------------------------- scoring
class _FullHub:
    def __init__(self, data):
        self.data = data

    def get(self, symbol, tf):
        df = self.data.get((symbol, tf))
        return _Frame(df) if df is not None else None


def score(rows, data, horizons, slippage_bp, cost_contract=0.0, delta=0.5):
    """Score with the live scoring code, then subtract the round-trip cost.
    v6.1.3: cost_contract > 0 = $ per option contract (round trip, e.g. $2.16 = $0.08 fees + $1 fill each way). A
    contract moves about 100 × delta $ per $1 of stock, so the cost is that many $ of stock move: as a % of each
    signal's own price. Crypto (no options) keeps slippage_bp. The round-trip % used is logged as cost_rt."""
    log = _mem_log(horizons)
    log.rows = rows
    # results are only filled in where the data actually reaches (never past the last downloaded candle)
    last = min(df.index[-1] for (s, tf), df in data.items() if tf == "1m" and len(df))
    clock.set_sim(last)
    try:
        log.update(_FullHub(data))
    finally:
        clock.set_sim(None)
    cost_bp = 2 * slippage_bp / 100.0                      # % per round trip
    for r in rows:
        cost = cost_bp
        en_ = r.get("entry")
        if (cost_contract and cost_contract > 0 and delta > 0 and "/" not in str(r.get("symbol", ""))
                and en_ is not None and np.isfinite(en_) and en_ > 0):
            cost = cost_contract / (100.0 * delta * float(en_)) * 100.0
        r["cost_rt"] = round(cost, 5)
        for h in horizons:
            v = r.get(f"ret_{h}")
            if v is not None and np.isfinite(v):
                r[f"ret_{h}"] = round(v - cost, 4)
        st, en, rm = r.get("stop"), r.get("entry"), r.get("r_mult")
        if st is not None and np.isfinite(st) and en is not None and np.isfinite(en) and abs(en - st) > 0:
            for k in ("r_mult", "r_t1t2", "r_trail", "r_partial", "r_time30", "r_invalid"):
                v = r.get(k)
                if v is not None and np.isfinite(v):
                    r[k] = round(v - cost / 100 * en / abs(en - st), 2)
            # v3.2 window exits: each in its own R
            ad = r.get("atr_d")
            stt = r.get("stop_tight")
            base = abs(en - stt) if stt is not None and np.isfinite(stt) else abs(en - st)
            for k, rk in (("r_wide4h", 2 * base), ("r_wtrail4h", 2 * base), ("r_scale4h", 1.5 * base),
                          ("r_ema9trail", base),
                          *[(k, abs(en - st)) for k in ("r_e21", "r_e21b", "r_e21h", "r_e21arm", "r_e21arm05",
                                                         "r_atrtr", "r_adapt")],
                          ("r_dstop4h", 0.25 * ad if ad is not None and np.isfinite(ad) else np.nan)):
                v = r.get(k)
                if v is not None and np.isfinite(v) and np.isfinite(rk) and rk > 0:
                    r[k] = round(v - cost / 100 * en / rk, 2)
        r["source"] = r.get("source", "")
    return rows


# ---------------------------------------------------------------------------------------------- run
def _run_key(settings, cfg, syms):
    """Identifies a run so finished weeks can be reused after a stop or crash."""
    import hashlib
    import json as _json
    from . import actions
    actions.configure(cfg)
    blob = _json.dumps(dict(s=syms, step=settings.step_min, h=settings.horizons, th=settings.trend_horizon,
                            win=list(getattr(settings, "windows", []) or []), tape=bool(getattr(settings, "tape", False)),
                            rules=actions.RULES, z=[cfg.get(k) for k in ("zone_alerts", "zone_confidence",
                                                                         "zone_alert_min_strength",
                                                                         "zone_alert_cooldown_min",
                                                                         "alert_score", "alerts_direction")],
                            v=BACKTEST_VERSION, app=_app_version()), sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


BACKTEST_VERSION = 14         # bump when results would differ, so old saved weeks aren't reused


def _app_version() -> str:
    """v5.5: the app version is part of the key too, so an update never reuses weeks replayed by older code
    (before 5.5, the same dates after an update could quietly come back from the old run)."""
    try:
        from ..version import VERSION
        return str(VERSION)
    except Exception:  # noqa: BLE001
        return ""


def run(settings: Settings, provider, groups, cfg, data_dir: Path, out_csv: Path, progress=None, log=None,
        workers=None, cancel=None, stop_file=None, compare=True):
    """Download, replay (in parallel, by week), score and save. Returns (DataFrame, info dict)."""
    from .symbols import is_schwab as _sch
    skipped = [s for s in settings.symbols if _sch(s)]
    syms = [s for s in settings.symbols if not _sch(s)]       # v3.9: Schwab-only tickers have no past candles here
    if skipped and log:
        log(f"Skipping {', '.join(skipped)}: no backtest data for index / futures tickers")
    by_sym = {s: g for g in groups for s in g["symbols"]}
    context = sorted(({by_sym[s].get("benchmark") for s in syms if s in by_sym and by_sym[s].get("benchmark")}
                      | ({"SPY", "QQQ"} if any("/" not in s for s in syms) else set()))   # v3: market tilt
                     - {None} - set(syms))
    allsyms = syms + context
    # groups as the scanner sees them: the chosen tickers + their benchmarks only
    sub_groups = []
    for g in groups:
        ss = [s for s in g["symbols"] if s in allsyms]
        if ss:
            sub_groups.append(dict(g, symbols=ss))
    for s in allsyms:
        if s not in by_sym:
            sub_groups.append({"name": "Backtest", "benchmark": None, "symbols": [s]})
    # plain settings only (the live app keeps links to its feeds in cfg; those can't go to worker processes)
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_") and isinstance(v, (str, int, float, bool, list,
                                                                                      dict, tuple, type(None)))}
    cfg["bt_windows"] = list(getattr(settings, "windows", []) or [])
    # v3.2: VIX + 3-month VIX daily closes (FRED, no key) for the VIX band; cached next to the candles
    vix_file = Path(data_dir) / "vix_hist.json"
    try:
        import json as _json
        from .macro import vix_history
        vh = vix_history()
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        vix_file.write_text(_json.dumps(vh), encoding="utf-8")
        cfg["vix_hist"] = vh
    except Exception as e:  # noqa: BLE001
        try:
            import json as _json
            cfg["vix_hist"] = _json.loads(vix_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            cfg["vix_hist"] = []
            if log:
                log(f"VIX history unavailable ({str(e)[:60]}): the VIX band falls back to SPY's own volatility")
    # v3.9: VIX term structure by day for vix_ts_d: FRED's VIX / VIX3M closes, plus VIX9D where the live app saved
    # Schwab's (vix_ts_hist.json in your data folder)
    try:
        import json as _json
        th = {str(r[0]): [None, r[1], r[2]] for r in (cfg.get("vix_hist") or []) if len(r) >= 3 and r[1] and r[2]}
        f = Path(data_dir).parent / "vix_ts_hist.json"
        if f.exists():
            th.update(_json.loads(f.read_text(encoding="utf-8")))
        cfg["vix_ts_hist"] = th
    except Exception:  # noqa: BLE001
        cfg["vix_ts_hist"] = {}
    t_all = time.time()
    if log:
        log("Getting past candles (cached after the first run)…")
    from .macro import MACRO_SYMS
    macro_syms = [s for s in MACRO_SYMS if s not in allsyms]
    download._stop = str(stop_file) if stop_file else ""     # v5.7: Stop is checked during the download
    try:
        download(provider, allsyms, settings.start, settings.end, data_dir,
                 progress=(lambda i, n: progress("download", i, n)) if progress else None, log=log, extra=macro_syms)
    except Exception as e:  # noqa: BLE001  — bond ETFs are optional: retry without them
        if log:
            log(f"Bond data for the macro read failed ({str(e)[:80]}); continuing without it")
        macro_syms = []
        download(provider, allsyms, settings.start, settings.end, data_dir,
                 progress=(lambda i, n: progress("download", i, n)) if progress else None, log=log)
    has_crypto = any("/" in s for s in syms)
    days = calendar_days(settings.start, settings.end) if has_crypto else trading_days(settings.start, settings.end)
    cfg = dict(cfg, bt_tape=bool(getattr(settings, "tape", False)))   # v6.3: replay workers read this
    tape_info = {}
    if getattr(settings, "tape", False):                  # v6.3: the trade tape, as 5-second buckets
        key_, sec_ = getattr(provider, "key", ""), getattr(provider, "secret", "")
        feed_ = str(getattr(getattr(provider, "feed", None), "value", getattr(provider, "feed", ""))).lower()
        if not (key_ and sec_):
            if log:
                log("Tape: needs Alpaca keys (demo data has no tape); replaying without it")
        else:
            if feed_ and feed_ != "sip" and log:
                log("Tape: your Alpaca feed is IEX, not SIP; the tape download asks for SIP and may be refused")
            from . import tape_hist as TH
            tdays = trading_days(settings.start, settings.end)
            try:
                tape_info = TH.download(Path(data_dir) / "tape", [s for s in syms if "/" not in s], tdays, key_, sec_,
                                        log=log or (lambda m: None),
                                        progress=(lambda i, n: progress("tape", i, n)) if progress else (lambda i, n: None),
                                        stop_file=str(stop_file) if stop_file else None,
                                        detail=_throttled(lambda f, t: progress("tape_pct", int(f * 1000), 1000, text=t))
                                        if progress else (lambda f, t: None))
            except Exception as e:  # noqa: BLE001
                tape_info = {"tape_error": str(e)[:200]}
                if log:
                    log(f"Tape download failed ({str(e)[:120]}); replaying without it")
            if tape_info.get("tape_failed_n") and log:
                log(f"Tape: {tape_info['tape_failed_n']} ticker-days failed (first: {tape_info['tape_failed'][:1]}); "
                    "those replay without tape")
    weeks: dict = {}
    for d in days:
        weeks.setdefault(pd.Timestamp(d).isocalendar()[:2], []).append(d)
    chunks = list(weeks.values())
    # finished weeks are kept, so a stopped / crashed run continues where it left off
    key = _run_key(settings, cfg, syms)
    run_dir = Path(data_dir) / "runs" / key
    run_dir.mkdir(parents=True, exist_ok=True)

    def wfile(c):
        return run_dir / f"{c[0]}_{c[-1]}.pkl"
    rows, steps, done, errors = [], 0, 0, {}
    failed: list = []                                         # v5.5.1: weeks that crashed (skipped, not fatal)
    todo = []
    for c in chunks:
        if wfile(c).exists():
            try:
                with open(wfile(c), "rb") as f:
                    r, n, errs = pickle.load(f)
                rows += r
                steps += n
                done += 1
                for k, v in errs.items():
                    errors[k] = errors.get(k, 0) + v
                continue
            except Exception:  # noqa: BLE001
                pass
        todo.append(c)
    from .sysinfo import free_ram_gb
    free = free_ram_gb()
    # v3.1.1: workers keep only their own weeks of candles (~300 MB each instead of ~450); keep 0.8 GB spare
    by_ram = max(1, int((free - 0.8) / 0.3)) if free == free else 6
    workers = workers or max(1, min(max(1, len(todo)), (os.cpu_count() or 2) - 2, 6, by_ram))  # leave room for the app
    if log:
        log(f"Replaying {len(days)} trading days of {', '.join(syms)} on {workers} processor cores"
            + (f" (limited by free memory: {free:.1f} GB free; close other programs or tick 'Pause live app' "
               f"for more)" if free == free and by_ram < min(6, (os.cpu_count() or 2) - 2) else "")
            + (f" ({done} of {len(chunks)} weeks already done earlier)" if done else "") + "…")
    if progress:
        progress("replay", done, len(chunks))

    def stopped():
        return (cancel is not None and cancel.is_set()) or (stop_file is not None and os.path.exists(stop_file))
    import multiprocessing as mp
    # "spawn" = fresh worker processes (what Windows always does; also safe next to the Qt app)
    if todo:
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
        try:
            futs = {ex.submit(run_chunk, str(data_dir), syms, context, sub_groups, cfg, c, settings.horizons,
                              settings.step_min, settings.trend_horizon, compare,
                              str(stop_file) if stop_file else None, macro_syms,
                              str(run_dir / f"{c[0]}_{c[-1]}.prog")): c for c in todo}
            pending = set(futs)

            def _fine(just=0):                                # v6.3.5: progress inside the weeks being replayed
                if not progress:
                    return
                part = float(just)
                for f_ in pending:
                    c_ = futs[f_]
                    try:
                        a_, b_ = (run_dir / f"{c_[0]}_{c_[-1]}.prog").read_text().split()
                        part += int(a_) / max(1, int(b_))
                    except Exception:  # noqa: BLE001
                        pass
                frac = min(1.0, (done + part) / max(1, len(chunks)))
                progress("replay_pct", int(frac * 1000), 1000,
                         text=f"{done + just} of {len(chunks)} week(s) finished, {len(pending)} running")

            def _ready():                                     # v5.7: look up every second, not once per week
                nonlocal pending
                while pending:
                    if stopped():
                        raise RuntimeError("stopped by you (finished weeks are kept: Run again to continue)")
                    done_, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                    _fine(len(done_))
                    yield from done_
            for f in _ready():
                if stopped():
                    raise RuntimeError("stopped by you (finished weeks are kept: Run again to continue)")
                try:
                    r, n, _, errs = f.result()
                except Exception as ex_:  # noqa: BLE001  — v5.5.1: a failed week is skipped, the rest still export
                    c_ = futs[f]
                    failed.append(f"{c_[0]} to {c_[-1]}")
                    k_ = f"week {c_[0]} to {c_[-1]} failed ({type(ex_).__name__}: {ex_})"[:160]
                    errors[k_] = errors.get(k_, 0) + 1
                    logging.getLogger(__name__).error("backtest %s", k_)
                    if log:
                        log(f"⚠ Skipped the week of {c_[0]}: {type(ex_).__name__}: {str(ex_)[:120]}. "
                            "The other weeks continue; Run again later to retry just that week.")
                    done += 1
                    if progress:
                        progress("replay", done, len(chunks))
                    continue
                with open(wfile(futs[f]), "wb") as fh:
                    pickle.dump((r, n, errs), fh)
                for k, v in errs.items():
                    errors[k] = errors.get(k, 0) + v
                rows += r
                steps += n
                done += 1
                if progress:
                    progress("replay", done, len(chunks))
        finally:
            for f in list(locals().get("futs", {})):
                f.cancel()
            procs = list(getattr(ex, "_processes", {}).values()) if stopped() else []
            ex.shutdown(wait=not procs, cancel_futures=True)
            for pr in procs:                   # stop: end the workers now instead of after their week
                try:
                    pr.terminate()
                except Exception:  # noqa: BLE001
                    pass
    if stopped():                                        # v5.7: don't start scoring after Stop
        raise RuntimeError("stopped by you (finished weeks are kept: Run again to continue)")
    if log:
        log(f"Scoring {len(rows):,} signals…")
    rows.sort(key=lambda r: r["time"])
    cols = _mem_log(settings.horizons).cols
    try:                                     # v5.5.1: the replayed signals are on disk before scoring starts
        pd.DataFrame(rows, columns=cols).to_csv(Path(out_csv).with_name("backtest_signals_unscored.csv"), index=False)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).exception("saving unscored signals")
    data = {}
    score_failed = ""
    try:
        data = load(data_dir, syms)
        score(rows, data, settings.horizons, settings.slippage_bp, getattr(settings, "cost_contract", 0.0),
              getattr(settings, "delta", 0.5))
    except Exception as e:  # noqa: BLE001  — v5.5.1: never lose the replay to a scoring error
        score_failed = f"{type(e).__name__}: {e}"[:200]
        logging.getLogger(__name__).exception("scoring")
        if log:
            log(f"⚠ Scoring failed ({score_failed[:120]}). The signals are still exported, without results.")
    df = pd.DataFrame(rows, columns=cols)
    tmp = Path(out_csv).with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, out_csv)
    if cfg.get("bt_save_candles", True) and days and data:            # v5.3: regular-hours 1-min candles, for 1–5 min studies
        try:
            if log:
                log("Saving the 1-minute candles for later studies…")
            from .timeframes import et_parts
            md = Path(out_csv).parent / "ml_data"
            md.mkdir(exist_ok=True)
            frames = []
            for sym in syms:
                d1 = data.get((sym, "1m"))
                if d1 is None or d1.empty:
                    continue
                mins, dd = et_parts(d1.index)
                mins, dd = np.asarray(mins), np.asarray(dd)
                m = (mins >= 570) & (mins < 960)
                if "/" not in sym:
                    d1 = d1[m]
                d1 = d1[(d1.index >= pd.Timestamp(str(days[0]), tz="America/New_York").tz_convert("UTC")) &
                        (d1.index < (pd.Timestamp(str(days[-1]), tz="America/New_York") +
                                     pd.Timedelta(days=1)).tz_convert("UTC"))]
                if len(d1):
                    frames.append(d1[["open", "high", "low", "close", "volume"]].assign(symbol=sym))
            if frames:
                cd = pd.concat(frames)
                cd.index.name = "time"
                cd.to_csv(md / f"candles_{days[0]}_to_{days[-1]}.csv.gz", compression="gzip")
        except Exception:  # noqa: BLE001
            logging.getLogger(__name__).exception("saving candles")
    info = dict(days=len(days), steps=steps, signals=len(df), seconds=time.time() - t_all, symbols=syms,
                context=context, start=str(days[0]) if days else "", end=str(days[-1]) if days else "",
                windows=list(getattr(settings, "windows", []) or []),
                slippage_bp=settings.slippage_bp, cost_contract=getattr(settings, "cost_contract", 0.0),
                tape=bool(getattr(settings, "tape", False)), **tape_info, errors=errors, compare=compare, run_key=key,
                error_rate=sum(errors.values()) / max(1, steps * len(syms)),
                failed_weeks=failed, partial=bool(failed or score_failed), score_failed=score_failed,
                skipped_moments=sum(v for k, v in errors.items() if k.startswith("skipped")))
    if failed and log:
        log(f"⚠ PARTIAL results: {len(failed)} of {len(chunks)} weeks failed ({', '.join(failed[:6])}"
            + ("…" if len(failed) > 6 else "") + "). Everything else is in the export.")
    return df, info


# ---------------------------------------------------------------------------------------------- summary
def summarize(df: pd.DataFrame, by: str, horizons=("1m", "5m", "15m", "1h", "1d", "5d")) -> pd.DataFrame:
    """Count, win % and average result per group (positive = the signal was right)."""
    if df.empty or by not in df.columns:
        return pd.DataFrame()
    d = df.copy()
    d[by] = d[by].fillna("").astype(str).replace({"": "(none)", "nan": "(none)"})
    if by == "signal":                       # alerts carry prices in their text: group them by type
        import re
        d[by] = d[by].map(lambda x: re.sub(r"\s+", " ", re.sub(r"[-+−]?\d[\d.,]*(?:–[\d.,]+)?(?![\dA-Za-z])", "", x))
                          .replace(" ,", ",").strip(" ,·"))
    out = []
    for key, g in d.groupby(by):
        row = {by: key, "count": len(g)}
        for h in horizons:
            v = pd.to_numeric(g.get(f"ret_{h}"), errors="coerce").dropna()
            row[f"win % {h}"] = round((v > 0).mean() * 100, 1) if len(v) else np.nan
            row[f"avg % {h}"] = round(v.mean(), 3) if len(v) else np.nan
            if h in ("15m", "1h"):                 # v3.5: the underlying's move in dollars (its way +)
                en = pd.to_numeric(g.get("entry"), errors="coerce")
                usd = (pd.to_numeric(g.get(f"ret_{h}"), errors="coerce") / 100 * en).dropna()
                row[f"avg $ {h}"] = round(usd.mean(), 2) if len(usd) else np.nan
        fh = g["first_hit"].fillna("")
        hits = fh[fh != ""]
        row["target first %"] = round((hits == "target").mean() * 100, 1) if len(hits) else np.nan
        rm = pd.to_numeric(g["r_mult"], errors="coerce").dropna()
        row["avg R"] = round(rm.mean(), 2) if len(rm) else np.nan
        row["median R"] = round(rm.median(), 2) if len(rm) else np.nan       # not pulled around by a few big wins
        out.append(row)
    res = pd.DataFrame(out).sort_values("count", ascending=False)
    return res.reset_index(drop=True)


def clean_signal(sr: pd.Series) -> pd.Series:
    """Alert texts carry prices ('in sell zone 657.72–658.27'): strip numbers so alerts group by type."""
    import re
    return sr.fillna("").astype(str).map(
        lambda x: re.sub(r"\s+", " ", re.sub(r"[-+−]?\d[\d.,]*(?:–[\d.,]+)?(?![\dA-Za-z])", "", x))
        .replace(" ,", ",").strip(" ,·★:"))


def summarize_paths(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """v3.3.3: what price did after the alerts in each group, with no stop or target.
    Moves are signed by the alert's direction: 'went to' = the best move the alert's way (median), 'against' = the
    worst move the other way (median). 'half-ATR first' = how often price moved half a day's range the alert's way
    before moving that much against it. 'ended' = median move the alert's way at the window's end.
    Signals with a plan also show the SUGGESTED stop / T1 / T2 distance (median %), how often the day's path reached
    T1 and touched the stop (each on its own), how often T1 came before the stop, and the plan's average R."""
    if df.empty or by not in df.columns:
        return pd.DataFrame()
    d = df.copy()
    d[by] = d[by].fillna("").astype(str).replace({"": "(none)", "nan": "(none)"})
    if by == "signal":
        import re
        d[by] = d[by].map(lambda x: re.sub(r"\s+", " ", re.sub(r"[-+−]?\d[\d.,]*(?:–[\d.,]+)?(?![\dA-Za-z])", "", x))
                          .replace(" ,", ",").strip(" ,·"))
    side = pd.to_numeric(d.get("side"), errors="coerce").fillna(0)
    d = d[side != 0]
    side = side[side != 0]
    out = []
    for key, g in d.groupby(by):
        sg = side.loc[g.index]
        row = {by: key, "count": len(g)}
        for w in ("15m", "1h", "4h", "day"):
            up = pd.to_numeric(g.get(f"p_up_{w}"), errors="coerce")
            dn = pd.to_numeric(g.get(f"p_dn_{w}"), errors="coerce")
            en = pd.to_numeric(g.get(f"p_end_{w}"), errors="coerce")
            fav = np.where(sg > 0, up, -dn)
            adv = np.where(sg > 0, dn, -up)
            fav, adv = pd.Series(fav, index=g.index).dropna(), pd.Series(adv, index=g.index).dropna()
            end = (en * sg).dropna()
            row[f"went to {w}"] = round(fav.median(), 2) if len(fav) else np.nan
            row[f"against {w}"] = round(adv.median(), 2) if len(adv) else np.nan
            if w in ("15m", "1h"):                 # v3.5: the same in dollars, and how fast the best move came
                en_ = pd.to_numeric(g.get("entry"), errors="coerce")
                fus = (pd.Series(fav, dtype=float).reindex(g.index) / 100 * en_).dropna() if len(fav) else fav
                aus = (pd.Series(adv, dtype=float).reindex(g.index) / 100 * en_).dropna() if len(adv) else adv
                row[f"best $ {w}"] = round(fus.median(), 2) if len(fus) else np.nan
                row[f"worst $ {w}"] = round(aus.median(), 2) if len(aus) else np.nan
                tu = pd.to_numeric(g.get(f"p_tup_{w}"), errors="coerce")
                td = pd.to_numeric(g.get(f"p_tdn_{w}"), errors="coerce")
                tb = pd.Series(np.where(sg > 0, tu, td), index=g.index).dropna()
                row[f"min to best {w}"] = round(tb.median(), 0) if len(tb) else np.nan
            if w in ("1h", "day"):
                row[f"ended {w}"] = round(end.median(), 2) if len(end) else np.nan
        # v3.3.3: the suggested plan next to the actual path (signals that carry a stop / target)
        en = pd.to_numeric(g.get("entry"), errors="coerce")
        stp = pd.to_numeric(g.get("stop"), errors="coerce")
        tgt = pd.to_numeric(g.get("target"), errors="coerce")
        t2 = pd.to_numeric(g.get("target2"), errors="coerce")
        has = en.notna() & stp.notna() & tgt.notna() & (en > 0)
        if has.any():
            sgh = sg[has]
            stop_pct = ((en - stp).abs() / en * 100)[has]
            tgt_pct = ((tgt - en).abs() / en * 100)[has]
            row["suggested stop"] = round(-stop_pct.median(), 2)
            row["suggested T1"] = round(tgt_pct.median(), 2)
            t2p = ((t2 - en).abs() / en * 100)[has & t2.notna()]
            row["suggested T2"] = round(t2p.median(), 2) if len(t2p) else np.nan
            up = pd.to_numeric(g.get("p_up_day"), errors="coerce")[has]
            dn = pd.to_numeric(g.get("p_dn_day"), errors="coerce")[has]
            fav = pd.Series(np.where(sgh > 0, up, -dn), index=sgh.index)
            adv = pd.Series(np.where(sgh > 0, -dn, up), index=sgh.index)      # size of the worst move against
            ok = fav.notna() & adv.notna()
            if ok.any():
                row["T1 reached (day) %"] = round((fav[ok] >= tgt_pct[ok]).mean() * 100, 1)
                row["stop touched (day) %"] = round((adv[ok] >= stop_pct[ok]).mean() * 100, 1)
            fh = g.get("first_hit")
            if fh is not None:
                f = fh.fillna("").astype(str)[has]
                dec = f.isin(["target", "stop"])
                row["T1 before stop %"] = round((f[dec] == "target").mean() * 100, 1) if dec.any() else np.nan
            rm = pd.to_numeric(g.get("r_mult"), errors="coerce")[has].dropna()
            row["plan avg R"] = round(rm.mean(), 2) if len(rm) else np.nan
        fst = g.get("p_first")
        if fst is not None:
            f = fst.fillna("").astype(str)
            want = np.where(sg > 0, "up", "down")
            dec = f.isin(["up", "down"])
            row["half-ATR first %"] = round((f[dec] == pd.Series(want, index=g.index)[dec]).mean() * 100, 1) \
                if dec.any() else np.nan
            tm = pd.to_numeric(g.get("p_first_min"), errors="coerce")[dec & (f == pd.Series(want, index=g.index))]
            row["min to half-ATR"] = round(tm.median(), 0) if len(tm.dropna()) else np.nan
        out.append(row)
    if not out:
        return pd.DataFrame()
    return pd.DataFrame(out).sort_values("count", ascending=False).reset_index(drop=True)


def base_rate(df: pd.DataFrame, horizons=("1h", "1d", "5d")) -> dict:
    """v3.1.1: how often price was simply higher after each horizon, at every logged moment of the run (any signal,
    any direction): the market's own drift in this period. A buy signal only has an edge above this."""
    out = {}
    if df is None or df.empty:
        return out
    d = df.drop_duplicates(["symbol", "time"]) if {"symbol", "time"} <= set(df.columns) else df
    for h in horizons:
        v = pd.to_numeric(d.get(f"chg_{h}"), errors="coerce").dropna()
        if len(v) >= 20:
            out[h] = ((v > 0).mean() * 100, v.mean(), len(v))
    return out


def add_hour(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_datetime(df["time"], errors="coerce")
    m = t.dt.hour * 60 + t.dt.minute
    bins = [(570, 600, "9:30–10:00"), (600, 660, "10–11"), (660, 720, "11–12"), (720, 780, "12–1"),
            (780, 840, "1–2"), (840, 900, "2–3"), (900, 960, "3–4 (power hour)")]
    lab = pd.Series("", index=df.index)
    for a, b, name in bins:
        lab[(m >= a) & (m < b)] = name
    df = df.copy()
    df["time_of_day"] = lab
    return df
