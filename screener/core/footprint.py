"""v3.7 compact footprints: buy / sell volume at each price row of each 1-minute candle.

* Trades are added in batches with numpy (one dictionary update per price row and minute, not per trade).
* A finished minute is frozen into three small arrays (rows, buy, sell): a few hundred bytes instead of a
  dictionary of little lists. It still behaves like a read-only {row: (buy, sell)} mapping, so readers don't care.
* 1-minute candles are the base; 5m / 15m footprints are the same minutes added together (agg()).
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np


class Frozen(Mapping):
    """A finished candle: rows (prices), buy and sell volume as compact arrays."""
    __slots__ = ("r", "b", "s")

    def __init__(self, d: dict):
        rows = sorted(d)
        self.r = np.asarray(rows, dtype=np.float64)
        self.b = np.asarray([d[x][0] for x in rows], dtype=np.float32)
        self.s = np.asarray([d[x][1] for x in rows], dtype=np.float32)

    def __getitem__(self, row):
        i = int(np.searchsorted(self.r, row))
        if i < len(self.r) and abs(self.r[i] - row) < 1e-9:
            return (float(self.b[i]), float(self.s[i]))
        raise KeyError(row)

    def __iter__(self):
        return iter(self.r.tolist())

    def __len__(self):
        return len(self.r)

    def items(self):
        return zip(self.r.tolist(), zip(self.b.tolist(), self.s.tolist()))

    def values(self):
        return zip(self.b.tolist(), self.s.tolist())

    def thaw(self) -> dict:
        return {r: [b, s] for r, (b, s) in self.items()}


def step_for(price: float) -> float:
    """Row height: ~0.04% of the price, rounded to a 1/2/2.5/5 step, at least a cent."""
    raw = max(price * 0.0004, 0.01)
    mag = 10 ** np.floor(np.log10(raw))
    return float(min((1, 2, 2.5, 5, 10), key=lambda m: abs(m * mag - raw)) * mag)


def add(fp: dict, signed: list, keep: int = 1500) -> None:
    """fp = {"day", "step", "candles": {minute_epoch: dict | Frozen}}. signed = [(ts, price, size, sign)]."""
    if not signed:
        return
    n = len(signed)
    add_arrays(fp, np.fromiter((getattr(t[0], "value", 0) for t in signed), dtype=np.int64, count=n),
               np.fromiter((t[1] for t in signed), dtype=float, count=n),
               np.fromiter((t[2] for t in signed), dtype=float, count=n),
               np.fromiter((t[3] or 0 for t in signed), dtype=float, count=n), keep)


def add_arrays(fp: dict, ns, px, size, sgn, keep: int = 1500) -> None:
    """v5.7: the same, from arrays (time ns, price, size, side)."""
    ok = (px == px) & (sgn != 0)
    if not ok.any():
        return
    st, cs = fp["step"], fp["candles"]
    sec = ns[ok] // 1_000_000_000
    k = sec // 60 * 60
    ri = np.rint(px[ok] / st).astype(np.int64)
    sz = size[ok].astype(float)
    side = np.where(sgn[ok] > 0, 0, 1).astype(np.int64)
    k0, r0 = int(k.min()), int(ri.min())
    span = int(ri.max()) - r0 + 1
    comp = (((k - k0) // 60) * span + (ri - r0)) * 2 + side
    u, inv = np.unique(comp, return_inverse=True)
    tot = np.bincount(inv, weights=sz)
    for code, v in zip(u.tolist(), tot.tolist()):
        sd = code & 1
        rest = code >> 1
        kk = k0 + (rest // span) * 60
        row = round((r0 + rest % span) * st, 6)
        c = cs.get(kk)
        if c is None:
            c = cs[kk] = {}
        elif isinstance(c, Frozen):            # a late trade for a finished minute: reopen it
            c = cs[kk] = c.thaw()
        cell = c.get(row)
        if cell is None:
            cell = c[row] = [0.0, 0.0]
        cell[sd] += v
    newest = int(k.max())
    for kk in [x for x, c in cs.items() if x < newest and not isinstance(c, Frozen)]:
        cs[kk] = Frozen(cs[kk])                # finished minutes → compact
    if len(cs) > keep:                         # crypto: keep the last ~25 hours of minutes
        for kk in sorted(cs)[:-keep]:
            cs.pop(kk, None)


def agg(candles: dict, sec: int, keys=None) -> dict:
    """Minutes → {bucket_epoch: {row: [buy, sell]}} for 5m (300) / 15m (900) / 1m (60)."""
    out: dict = {}
    for kk in (keys if keys is not None else list(candles)):
        c = candles.get(kk)
        if c is None:
            continue
        d = out.setdefault(kk // sec * sec, {})
        for row, (b, s) in list(c.items()):
            v = d.get(row)
            if v is None:
                d[row] = [b, s]
            else:
                v[0] += b
                v[1] += s
    return out
