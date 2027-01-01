"""Buy / sell marking by the live bid and ask, with no guessing.

A trade counts as a buy only if it printed at or above the ask, and as a sell only if it printed at or below the
bid, against a quote that is still fresh. Everything else has no side: prints between the bid and ask, trades with
no fresh quote, and off-exchange (dark-pool) prints, which are kept as a separate count. There is no tick rule:
an up-tick is not treated as a buy. For venues that report the aggressor side themselves (e.g. crypto
exchanges), that side is used as given.

Vectorized with NumPy, so a burst of thousands of trades is marked in one pass. This is the step that feeds the
Flow box (flow_box.py) and the session totals it reads.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

QUOTE_MAX_AGE = 5.0          # seconds; an older quote is not used to mark trades


@dataclass
class Quote:
    bid: float
    ask: float
    t: float                 # epoch seconds the quote was received


def mark_sides(px, dark=None, quote: Quote | None = None, reported_side=None, now: float | None = None) -> np.ndarray:
    """Side of each trade: +1 buy (at or above the ask), -1 sell (at or below the bid), 0 no side.

    px            trade prices
    dark          True where the print is off-exchange (dark pool): always 0
    quote         the latest bid / ask; ignored if older than QUOTE_MAX_AGE
    reported_side the venue's own aggressor side (+1 / -1, NaN where not reported); used as given
    """
    px = np.asarray(px, float)
    m = len(px)
    now = time.time() if now is None else now
    side = np.zeros(m)
    if quote is not None and now - quote.t < QUOTE_MAX_AGE:
        at_ask = px >= quote.ask if quote.ask > 0 else np.zeros(m, bool)
        at_bid = (px <= quote.bid) & (px > 0) if quote.bid > 0 else np.zeros(m, bool)
        side = np.where(at_ask, 1.0, np.where(at_bid, -1.0, 0.0))
    if dark is not None:
        side = np.where(np.asarray(dark, bool), 0.0, side)
    if reported_side is not None:
        rs = np.asarray(reported_side, float)
        side = np.where(np.isnan(rs), side, rs)
    return side


def summarize(sizes, sides, dark=None) -> dict:
    """Totals for a window of trades: bought at the ask, sold at the bid, and how much of the volume had a side.

    → {"buy", "sell", "net", "buy_share" (None if nothing was marked), "marked", "dark", "between"}
    where marked / dark / between are shares of the total volume."""
    sz = np.asarray(sizes, float)
    sd = np.asarray(sides, float)
    dk = np.zeros(len(sz), bool) if dark is None else np.asarray(dark, bool)
    total = float(sz.sum())
    buy = float(sz[sd > 0].sum())
    sell = float(sz[sd < 0].sum())
    dark_v = float(sz[dk].sum())
    between = total - buy - sell - dark_v
    share = (lambda v: v / total) if total > 0 else (lambda v: 0.0)
    return {"buy": buy, "sell": sell, "net": buy - sell,
            "buy_share": buy / (buy + sell) if buy + sell > 0 else None,
            "marked": share(buy + sell), "dark": share(dark_v), "between": share(max(between, 0.0))}
