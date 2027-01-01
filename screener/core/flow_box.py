"""v7.3.4: the chart's order flow box, from trades marked by the bid / ask only.

A trade at or above the ask is a buy, at or below the bid a sell. Anything else gets no side and isn't counted
as either: trades between the bid and ask, trades without a fresh quote, and off-exchange / dark-pool prints
(reported late, often at the midpoint, so the quote at the time can't be matched). The box says how much of the
volume was marked. Totals run from when the app connected (regular hours only); there's no guessed backfill.
Context, not a signal: nothing here has been tested for an edge.
"""
from __future__ import annotations

import time

import numpy as np


def _fmt(v: float) -> str:
    a = abs(v)
    s = "+" if v > 0 else "−" if v < 0 else ""
    if a >= 1e6:
        return f"{s}{a / 1e6:.1f}M"
    if a >= 1e3:
        return f"{s}{a / 1e3:.0f}k"
    return f"{s}{a:.0f}"


PROXY = {"SPX": "SPY", "$SPX": "SPY", "^SPX": "SPY", "SPXW": "SPY", "ES1!": "SPY", "/ES": "SPY", "ES": "SPY",
         "MES1!": "SPY", "/MES": "SPY", "NDX": "QQQ", "$NDX": "QQQ", "^NDX": "QQQ", "NQ1!": "QQQ", "/NQ": "QQQ",
         "NQ": "QQQ", "MNQ1!": "QQQ", "/MNQ": "QQQ", "SOX": "SMH", "$SOX": "SMH", "^SOX": "SMH"}


MIN_SH = 20_000          # v7.3.4: fewer shares than this in a window → "thin", no percentage


def flow_symbol(sym: str) -> str:
    """v7.3.1: indexes and futures have no trades in the app (SPX is calculated; futures come as Schwab quotes):
    their box shows the matching ETF's flow."""
    return PROXY.get(str(sym).upper(), sym)


def read(hub, sym: str, cvd=None, closes=None, now: float | None = None, mode: str = "x") -> dict:
    """→ {"rows": [(label, buy share | nan | -1 thin, net shares)], "big": (buy, sell, dark), "cover": (marked,
    dark, between) shares of volume, "since", "gap_min", "spark", "note", "live"}"""
    now = time.time() if now is None else now
    crypto = "/" in sym
    try:
        _d, o_ep, c_ep = hub._sess_bounds()
    except Exception:  # noqa: BLE001
        _d, o_ep, c_ep = None, now - 86400, now + 86400
    end = now if crypto else min(now, c_ep)
    closed = (not crypto) and now >= c_ep
    rows = []
    sd = getattr(hub, "_sess_delta", {}).get(sym)
    ok = bool(sd) and len(sd) == 11 and (_d is None or sd[0] == _d)
    b, s_ = (sd[4], sd[5]) if ok else (0.0, 0.0)
    tot = (b + s_)
    rows.append(("Today", (b / tot if tot >= MIN_SH else -1.0) if tot > 0 else np.nan, b - s_))
    cover = None
    if ok and sd[7] > 0:
        cover = (tot / sd[7], sd[6] / sd[7], sd[8] / sd[7])
    dq = list(getattr(hub, "flow_buckets", {}).get(sym, ()))
    for lab, sec in (("30 min", 1800), ("5 min", 300)):
        lo = end - sec if crypto else max(end - sec, o_ep)
        win = [x for x in dq if lo <= x[0] < end and len(x) > 10]
        bb = sum(x[9] for x in win)
        ss = sum(x[10] for x in win)
        lab2 = ("Last " + lab + " of the day") if closed else lab
        if (bb + ss) == 0:
            rows.append((lab2, np.nan, 0.0))
        elif (bb + ss) < MIN_SH:
            rows.append((lab2, -1.0, bb - ss))
        else:
            rows.append((lab2, bb / (bb + ss), bb - ss))
    bp = [x for x in getattr(hub, "big_prints", {}).get(sym, ()) if end - 900 <= x[0] < end
          and (crypto or x[0] >= o_ep)]
    dark = [x for x in bp if len(x) > 3 and x[3]]
    lit = [x for x in bp if not (len(x) > 3 and x[3])]
    big = (sum(1 for x in lit if x[1] > 0), sum(1 for x in lit if x[1] < 0), len(dark))
    # delta today: the running bid / ask net by minute (real trades, not candle shapes)
    note, spark = "", []
    if ok and sd[10]:
        mins = sorted(sd[10])
        cum = np.cumsum([sd[10][m] for m in mins])
        spark = cum.tolist()
        if closes is not None and len(closes) >= 31 and len(mins) >= 30 and not closed:
            p = np.asarray(closes, float)
            t30 = int(end // 60) - 30
            past = [i for i, m in enumerate(mins) if m <= t30]
            if past:
                dc = cum[-1] - cum[past[-1]]
                dp = p[-1] - p[-31]
                span = max(float(np.nanmax(cum) - np.nanmin(cum)), 1.0)
                if abs(dc) / span < 0.05 or abs(dp) / max(p[-1], 1e-9) < 0.0005:
                    note = "flat"
                elif (dc > 0) == (dp > 0):
                    note = "agrees with price (30 min)"
                elif dp > 0:
                    note = "selling at the bid while price rises (30 min)"
                else:
                    note = "buying at the ask while price falls (30 min)"
    return {"rows": rows, "big": big, "spark": spark, "note": note, "cover": cover,
            "since": sd[3] if ok else None, "gap_min": float(sd[9] or 0) if ok else 0.0, "closed": closed,
            "live": ok and sd[7] > 0}


def _spark(vals, n=16) -> str:
    v = np.asarray(vals, float)[-n * 4:]
    if len(v) < 4:
        return ""
    v = v[::max(1, len(v) // n)][-n:]
    lo, hi = np.nanmin(v), np.nanmax(v)
    if not np.isfinite(lo) or hi - lo <= 0:
        return ""
    ch = "▁▂▃▄▅▆▇█"
    return "".join(ch[int((x - lo) / (hi - lo) * 7)] for x in v)


def _et(ep):
    import datetime as _dt
    try:
        from zoneinfo import ZoneInfo
        return _dt.datetime.fromtimestamp(ep, ZoneInfo("America/New_York"))
    except Exception:  # noqa: BLE001
        return _dt.datetime.fromtimestamp(ep)


def html(r: dict, fs: int = 9) -> str:
    G, R, M, W, Y = "#3fb950", "#f85149", "#9aa4b2", "#e8eaed", "#e3b341"
    src = r.get("src")
    h = (f"<div style='font-size:{fs}pt;color:{W}'><span style='color:{M}'>Order flow · at the bid / ask"
         + (f" · </span><span style='color:{Y}'>{src} flow</span>" if src else "</span>"))
    if not r.get("live"):
        return h + f"<br><span style='color:{M}'>no trades yet today (regular hours)</span></div>"
    h += "<table cellspacing='0' cellpadding='1'>"
    for lab, sh, net in r["rows"]:
        if lab == "Today" and r.get("since"):
            t_ = _et(r["since"])
            lab = "Since 9:30" if (t_.hour, t_.minute) <= (9, 31) else f"Since {t_.strftime('%I:%M').lstrip('0')}"
        if sh == -1.0:
            h += (f"<tr><td style='color:{W}'>{lab}&nbsp;</td><td style='color:{M}'>thin</td><td></td>"
                  f"<td style='color:{M}'>&nbsp;{_fmt(net)}</td></tr>")
            continue
        if sh == sh:
            n_g = int(round(sh * 10))
            bar = (f"<span style='color:{G}'>{'▮' * n_g}</span><span style='color:{R}'>{'▮' * (10 - n_g)}</span>")
            col = G if net > 0 else R if net < 0 else M
            h += (f"<tr><td style='color:{W}'>{lab}&nbsp;</td><td>{bar}</td><td style='color:{W}'>&nbsp;"
                  f"{sh * 100:.0f}%</td><td style='color:{col}'>&nbsp;{_fmt(net)}</td></tr>")
        else:
            h += f"<tr><td style='color:{W}'>{lab}&nbsp;</td><td style='color:{M}'>—</td><td></td><td></td></tr>"
    h += "</table>"
    cv = r.get("cover")
    if cv:
        col = G if cv[0] >= 0.5 else Y if cv[0] >= 0.3 else R
        h += (f"<span style='color:{M}'>Marked: </span><span style='color:{col}'>{cv[0] * 100:.0f}%</span>"
              f"<span style='color:{M}'> of volume · dark pool {cv[1] * 100:.0f}% · between bid/ask "
              f"{cv[2] * 100:.0f}% (no side)</span><br>")
    if r.get("gap_min", 0) >= 1:
        h += f"<span style='color:{Y}'>Missing {r['gap_min']:.0f} min (app was closed)</span><br>"
    b, s, d = r["big"]
    h += (f"$1M+ prints, 15 min: <span style='color:{G}'>{b} buy</span> · <span style='color:{R}'>{s} sell</span>"
          f" · <span style='color:{M}'>{d} dark (no side)</span>")
    sp = _spark(r.get("spark") or [])
    if sp:
        col = Y if "while" in (r.get("note") or "") else M
        h += (f"<br>Delta today <span style='color:#d2a8ff'>{sp}</span>"
              + (f" <span style='color:{col}'>{r['note']}</span>" if r.get("note") else ""))
    return h + "</div>"
