"""v5.6.2: restarts without losing the day's live data.

The app keeps some things only in memory because they're built from the live trade stream, not from candles:
  • the footprint (buy / sell volume at each price, per minute, today)
  • the 5-second order-flow buckets (the last 20 minutes: Current's "current" and push cost)
  • the session buy / sell totals (true tape CVD)
  • Current's events (absorption, tests, breaks)
They're saved to <data>/session_state.pkl.gz every 5 minutes (the heavy part on a background thread) and on close,
and restored at start-up. Then the trades missed while the app was closed are fetched from the data feed
(Alpaca for stocks, Coinbase for crypto) and added in, so the day stays continuous. Gaps over 2 hours, or a new
trading day, aren't backfilled (the footprint starts fresh each day anyway).
"""
from __future__ import annotations

import gzip
import logging
import pickle
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
ET = "America/New_York"
FILE = "session_state.pkl.gz"
MAX_GAP_MIN = 120
_LOCK = threading.Lock()


def _path(data_dir) -> Path:
    return Path(data_dir) / FILE


# ------------------------------------------------------------------------------------------------ snapshot
def _cell(c):
    from .footprint import Frozen
    if isinstance(c, Frozen):
        return ("F", c.r, c.b, c.s)
    return ("D", {float(k): [float(v[0]), float(v[1])] for k, v in c.items()})


def _uncell(x):
    from .footprint import Frozen
    if x[0] == "F":
        f = Frozen.__new__(Frozen)
        f.r, f.b, f.s = x[1], x[2], x[3]
        return f
    return dict(x[1])


def snapshot(hub, engine=None) -> dict:
    """On the UI thread: cheap copies (finished footprint minutes are immutable, so they're shared, not copied)."""
    fp = {}
    for sym, f in list(getattr(hub, "footprint", {}).items()):
        try:
            fp[sym] = dict(day=f["day"], step=f["step"], tf=f.get("tf", 60),
                           candles={k: (c if not isinstance(c, dict) else dict(c)) for k, c in f["candles"].items()})
        except Exception:  # noqa: BLE001
            continue
    snap = dict(saved_at=time.time(), day_et=str(pd.Timestamp.now(tz=ET).date()), fp=fp,
                buckets={s: [list(b) for b in dq] for s, dq in getattr(hub, "flow_buckets", {}).items() if dq},
                sess={s: list(v) for s, v in getattr(hub, "_sess_delta", {}).items()},
                tick=dict(getattr(hub, "_tick", {})))
    if engine is not None:
        snap["fish_events"] = {s: list(q) for s, q in engine.events.items()}
        snap["fish_seen"] = {s: list(v) for s, v in engine._abs_seen.items()}
    return snap


def write(snap: dict, data_dir) -> float:
    """Pickle + gzip (background-safe). → seconds taken."""
    t0 = time.time()
    out = dict(snap)
    out["fp"] = {s: dict(f, candles={k: _cell(c) for k, c in f["candles"].items()}) for s, f in snap["fp"].items()}
    p = _path(data_dir)
    tmp = p.with_suffix(".tmp")
    with _LOCK:
        with gzip.open(tmp, "wb", compresslevel=3) as fh:
            pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(p)
    return time.time() - t0


def save(hub, data_dir, engine=None, background: bool = False):
    try:
        snap = snapshot(hub, engine)
    except Exception:  # noqa: BLE001
        log.exception("session snapshot")
        return
    if background:
        threading.Thread(target=lambda: _safe_write(snap, data_dir), daemon=True, name="session-save").start()
    else:
        _safe_write(snap, data_dir)


def _safe_write(snap, data_dir):
    try:
        dt = write(snap, data_dir)
        log.info("session state saved in %.2fs", dt)
    except Exception:  # noqa: BLE001
        log.exception("session save")


# ------------------------------------------------------------------------------------------------ restore
def restore(hub, data_dir, engine=None) -> dict | None:
    """At start-up, before live trades flow. → {saved_at, gap_s, syms} or None."""
    p = _path(data_dir)
    if not p.exists():
        return None
    t0 = time.time()
    try:
        with gzip.open(p, "rb") as fh:
            d = pickle.load(fh)
    except Exception:  # noqa: BLE001
        log.exception("session restore: unreadable, starting fresh")
        return None
    saved = float(d.get("saved_at", 0))
    gap = time.time() - saved
    today = str(pd.Timestamp.now(tz=ET).date())
    same_day = d.get("day_et") == today
    n = 0
    for sym, f in (d.get("fp") or {}).items():
        crypto = "/" in sym
        if not (same_day or (crypto and gap < 6 * 3600)):
            continue
        try:
            hub.footprint[sym] = dict(day=f["day"], step=f["step"], tf=f.get("tf", 60),
                                      candles={int(k): _uncell(c) for k, c in f["candles"].items()})
            n += 1
        except Exception:  # noqa: BLE001
            continue
    if gap < 3 * 3600:
        for sym, rows in (d.get("buckets") or {}).items():
            dq = hub.flow_buckets[sym]
            have = {b[0] for b in dq}
            merged = sorted([r for r in rows if r[0] not in have] + [list(b) for b in dq], key=lambda b: b[0])
            dq.clear()
            dq.extend(merged[-dq.maxlen:] if dq.maxlen else merged)
    if same_day:
        sd = hub.__dict__.setdefault("_sess_delta", {})
        for sym, v in (d.get("sess") or {}).items():
            if sym not in sd:
                v = list(v)
                if len(v) == 11:                  # v7.3.4: minute keys come back as text from the file
                    v[10] = {int(k): float(x) for k, x in (v[10] or {}).items()}
                    try:                          # minutes the app was closed: no bid / ask, so not counted
                        gap_m = max(0.0, (time.time() - float(d.get("saved_at") or time.time())) / 60.0)
                        day_, o_ep, c_ep = hub._sess_bounds()
                        if gap_m > 1 and float(d.get("saved_at") or 0) < c_ep and time.time() > o_ep:
                            v[9] = float(v[9] or 0) + gap_m
                    except Exception:  # noqa: BLE001
                        pass
                sd[sym] = v
        for sym, v in (d.get("tick") or {}).items():
            hub._tick.setdefault(sym, tuple(v))
    if engine is not None and gap < 3 * 3600:
        for sym, evs in (d.get("fish_events") or {}).items():
            q = engine.events.setdefault(sym, deque(maxlen=200))
            for e in reversed(evs):
                q.appendleft(dict(e, sent=True))           # restored events never re-alert
        for sym, v in (d.get("fish_seen") or {}).items():
            engine._abs_seen.setdefault(sym, set()).update(tuple(x) for x in v)
    info = dict(saved_at=saved, gap_s=gap, syms=n, same_day=same_day, load_s=time.time() - t0)
    log.info("session restored: %s", info)
    return info


# ------------------------------------------------------------------------------------------------ backfill
def fetch_gap(provider, symbols, t_from: float, t_to: float, say=None) -> dict:
    """Background thread: trades between t_from and t_to (epoch s) per symbol. → {sym: [(ts, p, size, sign)]}"""
    out = {}
    get = getattr(provider, "get_recent_trades", None)
    if get is None:
        return out
    minutes = int((time.time() - t_from) / 60) + 2
    lo, hi = pd.Timestamp(t_from, unit="s", tz="UTC"), pd.Timestamp(t_to, unit="s", tz="UTC")
    for i, sym in enumerate(symbols):
        try:
            trades = get(sym, minutes) or []
        except Exception as e:  # noqa: BLE001
            log.info("backfill %s: %s", sym, e)
            continue
        keep = []
        for ts, p, sz, sg in trades:
            t = pd.Timestamp(ts)
            t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
            if lo < t < hi and p == p and sz:
                keep.append((t, float(p), float(sz), sg))
        if keep:
            keep.sort(key=lambda x: x[0])
            out[sym] = keep
        if say and i % 5 == 4:
            say(f"filling the gap… {i + 1}/{len(symbols)}")
    return out


def apply_gap(hub, trades: dict, t_to: float) -> int:
    """UI thread: add the missed trades to the footprint, the flow buckets and the session totals (tick rule for
    the side when the feed doesn't say). Live trades after t_to are untouched. → trades added."""
    from . import footprint as FP
    n = 0
    for sym, rows in trades.items():
        prev_p, prev_s, signed = None, 0, []
        for ts, p, sz, sg in rows:
            if sg is None:
                if prev_p is not None:
                    prev_s = 1 if p > prev_p else -1 if p < prev_p else prev_s
                s_ = prev_s
            else:
                s_ = int(sg)
            prev_p = p
            signed.append((ts, p, sz, s_))
        if not signed:
            continue
        try:                                                     # footprint (any time order is fine)
            day = signed[-1][0].tz_convert(ET).date()
            fp = hub.footprint.get(sym)
            if fp is None or fp["day"] != day:
                fp = hub.footprint[sym] = {"day": day, "step": FP.step_for(signed[-1][1]), "candles": {}, "tf": 60}
            FP.add(fp, signed)
        except Exception:  # noqa: BLE001
            log.exception("backfill footprint %s", sym)
        try:                                                     # 5-second buckets, merged in time order
            big = getattr(hub, "big_notional", 200_000.0)
            add: dict = {}
            for ts, p, sz, sg in signed:
                k = int(ts.timestamp()) // 5 * 5
                b = add.get(k)
                if b is None:
                    b = add[k] = [k, 0.0, 0.0, 0.0, 0.0, p, p, 0.0, 0.0, 0.0, 0.0]   # v7.6.1: same 11 fields as live (no bid/ask sides for missed trades)
                isbig = p * sz >= big
                if sg > 0:
                    b[1] += sz
                    b[3] += sz if isbig else 0
                elif sg < 0:
                    b[2] += sz
                    b[4] += sz if isbig else 0
                b[6] = p
                b[7] += p * sz
                b[8] += sz
            dq = hub.flow_buckets[sym]
            have = {b[0] for b in dq}
            merged = sorted([b for k, b in add.items() if k not in have] + [list(b) for b in dq], key=lambda b: b[0])
            dq.clear()
            dq.extend(merged[-dq.maxlen:] if dq.maxlen else merged)
        except Exception:  # noqa: BLE001
            log.exception("backfill buckets %s", sym)
        try:                                                     # session totals (regular hours; crypto all day)
            day_, o_ep, c_ep = hub._sess_bounds()
            sd = hub.__dict__.setdefault("_sess_delta", {})
            cur = sd.get(sym)
            if cur is None or cur[0] != day_:
                cur = sd[sym] = [day_, 0.0, 0.0, None, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {}]   # v7.6.1: the live layout
            for ts, p, sz, sg in signed:
                ep = ts.timestamp()
                if "/" not in sym and not (o_ep <= ep < c_ep):
                    continue
                if cur[3] is None or ep < cur[3]:
                    cur[3] = ep
                if sg > 0:
                    cur[1] += sz
                elif sg < 0:
                    cur[2] += sz
        except Exception:  # noqa: BLE001
            pass
        n += len(signed)
    return n
