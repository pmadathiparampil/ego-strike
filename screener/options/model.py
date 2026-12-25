"""Options positioning stats ("market-maker" levels) computed from an option chain.

Chain = DataFrame, one row per contract:
    sym, type ('C'/'P'), strike, expiry (Timestamp, 16:00 ET), oi, vol, iv, delta, gamma,
    bid, ask, last, last_size, last_t

Dealer-positioning assumption (the standard public GEX model, also SpotGamma's starting point):
customers are net SELLERS of calls and net BUYERS of puts, so dealers are long call gamma and short
put gamma. Call gamma counts +, put gamma counts −. Open interest updates once a day (prior close),
so the levels are "as of this morning"; intraday flow is tracked separately (hedging flow, UOA).

Levels:
    Gamma notional    $ of stock dealers must trade per 1% move (+ dampens moves, − amplifies)
    Zero Gamma        price where total dealer gamma flips sign (recomputed at hypothetical prices)
    Call Wall         strike with the largest call gamma — usually resistance
    Put Wall          strike with the largest put gamma — usually support
    Abs Gamma strike  strike with the most total gamma — a magnet / pin
    Key Delta strike  strike with the most delta notional
    Vol trigger (est) our estimate (not SpotGamma's proprietary level): price below which the
                      positive-gamma cushion is mostly gone (gamma curve < 25% of its value at spot)
    Max pain          strike where the nearest expiry's options are worth least at expiration
    Implied move      ±% from ~30-day ATM IV (1 day = IV/√252, 5 days = IV·√(5/252))
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import bs

ET = "America/New_York"


@dataclass
class OptionsStats:
    symbol: str = ""
    spot: float = np.nan
    asof: pd.Timestamp | None = None
    n_contracts: int = 0
    oi_date: str = ""
    gex_notional: float = np.nan        # $ per 1% move, + = positive gamma
    zero_gamma: float = np.nan
    flip_pct: float = np.nan            # % spot is above (+) / below (−) zero gamma
    vol_trigger: float = np.nan
    call_wall: float = np.nan
    put_wall: float = np.nan
    call_wall_flow: float = np.nan        # v5.6.9: walls with today's flow added (Study comparison only)
    put_wall_flow: float = np.nan
    zero_gamma_oi: float = np.nan         # v5.6.9: flip from open interest alone (when flow-adjusted)
    abs_gamma: float = np.nan
    key_delta: float = np.nan
    gamma_tilt: float = np.nan          # call gamma / put gamma (>1 = call-heavy)
    delta_ratio: float = np.nan         # put delta notional / call delta notional (negative number)
    vanna_notional: float = np.nan      # $ delta change per +1 vol point
    charm_notional: float = np.nan      # $ delta change per day (time decay)
    max_pain: float = np.nan
    max_pain_exp: str = ""
    atm_iv: float = np.nan              # %, ~30 days
    iv_rv: float = np.nan
    skew25: float = np.nan              # 25-delta put IV − 25-delta call IV, vol points
    em_pct: float = np.nan              # implied 1-day move %
    em5_pct: float = np.nan
    straddle_pct: float = np.nan        # nearest-expiry ATM straddle as % of spot
    straddle_exp: str = ""
    call_vol: float = 0.0
    put_vol: float = 0.0
    pc_vol: float = np.nan
    pc_oi: float = np.nan
    uoa: list = field(default_factory=list)
    uoa_count: int = 0
    uoa_top: str = ""
    strikes: np.ndarray = field(default_factory=lambda: np.array([]))
    call_gex: np.ndarray = field(default_factory=lambda: np.array([]))   # per strike, $ per 1%
    put_gex: np.ndarray = field(default_factory=lambda: np.array([]))    # per strike (negative)
    frozen: bool = False                # v3.2: True outside regular hours (levels = last regular-hours values)
    call_oi_k: np.ndarray = field(default_factory=lambda: np.array([]))  # v3.2: call open interest per strike
    call_vol_k: np.ndarray = field(default_factory=lambda: np.array([]))  # v3.2: call volume today per strike
    call_gex_0d: np.ndarray = field(default_factory=lambda: np.array([]))  # v6.4: the part expiring TODAY, per strike
    put_gex_0d: np.ndarray = field(default_factory=lambda: np.array([]))
    share_0d: float = np.nan             # v6.4: share of the gamma within ±1% of price that expires today
    curve_x: np.ndarray = field(default_factory=lambda: np.array([]))
    curve_y: np.ndarray = field(default_factory=lambda: np.array([]))
    error: str = ""

    def levels(self) -> list[tuple[str, float]]:
        out = [("Call Wall", self.call_wall), ("Put Wall", self.put_wall), ("Zero Γ", self.zero_gamma),
               ("Abs Γ", self.abs_gamma), ("Vol trig (est)", self.vol_trigger), ("Max pain", self.max_pain)]
        return [(n, v) for n, v in out if np.isfinite(v)]


def contract_label(row) -> str:
    e = row["expiry"]
    k = row["strike"]
    ks = f"{k:g}"
    return f"{e.month}/{e.day} {ks}{row['type']}"


def lean(typ: str, side: int, delta: float = np.nan) -> tuple[int, str]:
    """v3.3.1: what a print leans toward, from call/put AND where it traded.
    (+1 bullish, −1 bearish, 0 unclear) and a short plain-words reason.
    Deep in-the-money prints (|delta| ≥ 0.85) are usually rolls / stock replacement / dividend trades: unclear."""
    try:
        side = int(side or 0)
    except Exception:  # noqa: BLE001
        side = 0
    if side == 0:
        return 0, "Unclear: traded at mid"
    if np.isfinite(delta) and abs(delta) >= 0.85:
        return 0, "Unclear: deep in the money (often a roll or stock replacement)"
    if typ == "C":
        return (1, "Bullish: calls bought at the ask") if side > 0 else (-1, "Bearish-ish: calls sold at the bid "
                                                                           "(profit-taking or call writing)")
    return (-1, "Bearish (or a hedge): puts bought at the ask") if side > 0 else (1, "Bullish-ish: puts sold at the "
                                                                                     "bid (collecting premium)")


def mark_spreads(rows: list, window_s: float = 1.0) -> set:
    """v3.3.1: indexes of tape rows that look like legs of one multi-leg trade: same underlying, same size,
    within ~1 second, on two or more different contracts."""
    groups: dict = {}
    for i, r in enumerate(rows):
        try:
            ts = pd.Timestamp(r.get("ts"))
            if pd.isna(ts):
                continue
            key = (r.get("ticker", ""), int(r.get("size") or 0), int(ts.timestamp() // window_s))
        except Exception:  # noqa: BLE001
            continue
        groups.setdefault(key, []).append(i)
    out = set()
    for idx in groups.values():
        if len(idx) >= 2 and len({rows[j].get("contract") or rows[j].get("label") for j in idx}) >= 2:
            out.update(idx)
    return out


def trade_side(price, bid, ask) -> int:
    """+1 bought (at/near ask), −1 sold (at/near bid), 0 mid/unknown."""
    if not (np.isfinite(price) and np.isfinite(bid) and np.isfinite(ask)) or ask <= 0 or ask < bid:
        return 0
    spr = ask - bid
    if price >= ask - 0.25 * spr:
        return 1
    if price <= bid + 0.25 * spr:
        return -1
    return 0


def _fmt_money(v):
    a = abs(v)
    for u, d in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if a >= d:
            return f"${a / d:.1f}{u}"
    return f"${a:.0f}"


def compute(chain: pd.DataFrame, spot: float, symbol: str = "", rv20: float = np.nan,
            now: pd.Timestamp | None = None, uoa_min_premium: float = 250_000) -> OptionsStats:
    S = OptionsStats(symbol=symbol, spot=spot)
    now = now or pd.Timestamp.now(tz=ET)
    S.asof = now
    if chain is None or chain.empty or not np.isfinite(spot) or spot <= 0:
        S.error = "no chain"
        return S
    c = chain.copy()
    c = c[c["expiry"] >= now - pd.Timedelta(hours=1)]
    if c.empty:
        S.error = "no live expirations"
        return S
    c["T"] = ((c["expiry"] - now).dt.total_seconds() / (365.0 * 86400)).clip(lower=1 / (365 * 24))
    is_call = (c["type"] == "C").to_numpy()
    K = c["strike"].to_numpy(float)
    T = c["T"].to_numpy(float)
    oi = c["oi"].fillna(0).to_numpy(float)
    vol = c["vol"].fillna(0).to_numpy(float)

    # IV: fill gaps from the same expiry's nearest strikes, else a flat 40%
    iv = c["iv"].to_numpy(float).copy()
    bad = ~np.isfinite(iv) | (iv <= 0.01) | (iv > 5)
    if bad.any():
        c["_iv"] = np.where(bad, np.nan, iv)
        c["_iv"] = c.groupby("expiry")["_iv"].transform(lambda s: s.interpolate(limit_direction="both"))
        iv = c["_iv"].fillna(0.4).to_numpy(float)
    S.n_contracts = len(c)
    if "oi_date" in c.columns and c["oi_date"].notna().any():
        od = c["oi_date"].dropna().astype(str)
        od = od[od.str.len() >= 8]
        S.oi_date = str(od.max()) if len(od) else ""        # v3.4: the newest date (the first row could be stale)

    delta, gamma, vanna, charm = bs.greeks(spot, K, T, iv, is_call)
    # prefer the feed's gamma/delta when present (same model, their rates/dividends)
    if "gamma" in c.columns:
        g_feed = c["gamma"].to_numpy(float)
        gamma = np.where(np.isfinite(g_feed) & (g_feed > 0), g_feed, gamma)
    if "delta" in c.columns:
        d_feed = c["delta"].to_numpy(float)
        delta = np.where(np.isfinite(d_feed), d_feed, delta)

    sign = np.where(is_call, 1.0, -1.0)
    unit = oi * 100 * spot * spot * 0.01            # $ per 1% move per unit gamma
    gex = sign * gamma * unit
    S.gex_notional = float(gex.sum())
    call_g, put_g = float(gex[is_call].sum()), float(gex[~is_call].sum())
    S.gamma_tilt = call_g / abs(put_g) if put_g else np.nan
    dn = delta * oi * 100 * spot
    cd, pdl = float(dn[is_call].sum()), float(dn[~is_call].sum())
    S.delta_ratio = pdl / cd if cd else np.nan
    S.vanna_notional = float((sign * vanna * oi * 100 * spot * 0.01).sum())     # per 1 vol point
    S.charm_notional = float((sign * charm * oi * 100 * spot).sum())

    # ---- per strike ----
    try:                                               # v6.4: contracts expiring today (ET)
        _ex = c["expiry"]
        _ex = _ex.dt.tz_localize("America/New_York") if _ex.dt.tz is None else _ex.dt.tz_convert("America/New_York")
        _ed = _ex.dt.date.to_numpy()
        z0 = _ed == now.tz_convert("America/New_York").date()
    except Exception:  # noqa: BLE001
        z0 = np.zeros(len(K), dtype=bool)
    df = pd.DataFrame({"K": K, "call": np.where(is_call, gex, 0.0), "put": np.where(~is_call, gex, 0.0),
                       "dn": np.abs(dn), "coi": np.where(is_call, oi, 0.0), "cvol": np.where(is_call, vol, 0.0),
                       "c0": np.where(is_call & z0, gex, 0.0), "p0": np.where(~is_call & z0, gex, 0.0)})
    g = df.groupby("K").sum().sort_index()
    S.strikes = g.index.to_numpy(float)
    S.call_gex = g["call"].to_numpy(float)
    S.put_gex = g["put"].to_numpy(float)
    S.call_oi_k = g["coi"].to_numpy(float)
    S.call_vol_k = g["cvol"].to_numpy(float)
    S.call_gex_0d, S.put_gex_0d = g["c0"].to_numpy(float), g["p0"].to_numpy(float)
    try:
        near = np.abs(S.strikes / spot - 1) <= 0.01
        tot = (np.abs(S.call_gex) + np.abs(S.put_gex))[near].sum()
        S.share_0d = float((np.abs(S.call_gex_0d) + np.abs(S.put_gex_0d))[near].sum() / tot) if tot > 0 else np.nan
    except Exception:  # noqa: BLE001
        S.share_0d = np.nan
    if len(g):
        if g["call"].max() > 0:
            S.call_wall = float(g["call"].idxmax())
        if g["put"].min() < 0:
            S.put_wall = float(g["put"].idxmin())
        S.abs_gamma = float((g["call"].abs() + g["put"].abs()).idxmax())
        S.key_delta = float(g["dn"].idxmax())

    # ---- gamma curve at hypothetical prices -> zero gamma, vol trigger ----
    xs = np.linspace(spot * 0.7, spot * 1.3, 121)
    keep = oi > 0
    if keep.any():
        Kk, Tk, ivk, sk, oik = K[keep], T[keep], iv[keep], sign[keep], oi[keep]
        ys = np.array([float((sk * bs.gamma_only(x, Kk, Tk, ivk) * oik * 100 * x * x * 0.01).sum()) for x in xs])
        S.curve_x, S.curve_y = xs, ys
        cross = np.flatnonzero(np.diff(np.sign(ys)) != 0)
        if cross.size:
            # linear interpolation at each crossing, keep the one nearest to spot
            zs = [xs[i] - ys[i] * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i]) for i in cross]
            S.zero_gamma = float(min(zs, key=lambda z: abs(z - spot)))
            S.flip_pct = (spot / S.zero_gamma - 1) * 100
        y0 = float(np.interp(spot, xs, ys))
        if y0 > 0:
            below = xs <= spot
            lim = 0.25 * y0
            idx = np.flatnonzero(below & (ys < lim))
            vt = xs[idx[-1]] if idx.size else np.nan
            if np.isfinite(S.zero_gamma) and S.zero_gamma < spot:
                vt = max(vt, S.zero_gamma) if np.isfinite(vt) else S.zero_gamma
            S.vol_trigger = float(vt) if np.isfinite(vt) else np.nan
        elif np.isfinite(S.zero_gamma):
            S.vol_trigger = S.zero_gamma

    # ---- max pain (nearest expiry with open interest) ----
    exps = sorted(c.loc[c["oi"].fillna(0) > 0, "expiry"].unique())
    if exps:
        e0 = exps[0]
        sub = c[c["expiry"] == e0]
        ks = np.sort(sub["strike"].unique())
        cs, ps = sub[sub["type"] == "C"], sub[sub["type"] == "P"]
        pain = [float((cs["oi"] * np.maximum(0, k - cs["strike"])).sum() +
                      (ps["oi"] * np.maximum(0, ps["strike"] - k)).sum()) for k in ks]
        if pain:
            S.max_pain = float(ks[int(np.argmin(pain))])
            S.max_pain_exp = pd.Timestamp(e0).strftime("%m/%d")

    # ---- IV: ~30-day ATM, skew, implied move ----
    dte = (c["T"] * 365).to_numpy()
    exp_dte = pd.Series(dte, index=c.index).groupby(c["expiry"]).first()
    if len(exp_dte):
        e30 = (exp_dte - 30).abs().idxmin()
        sub = c[c["expiry"] == e30].copy()
        sub["_iv"] = iv[c.index.get_indexer(sub.index)]
        sub["_d"] = delta[c.index.get_indexer(sub.index)]
        atm = sub.iloc[(sub["strike"] - spot).abs().argsort()[:4]]
        a_iv = atm["_iv"][(atm["_iv"] > 0.01) & (atm["_iv"] < 5)]
        if len(a_iv):
            S.atm_iv = float(a_iv.mean() * 100)
            S.em_pct = S.atm_iv / np.sqrt(252)
            S.em5_pct = S.atm_iv * np.sqrt(5 / 252)
            if np.isfinite(rv20) and rv20 > 0:
                S.iv_rv = (S.atm_iv / 100) / rv20
        p25 = sub[(sub["type"] == "P")]
        c25 = sub[(sub["type"] == "C")]
        if len(p25) and len(c25):
            pi = p25.iloc[(p25["_d"] + 0.25).abs().argsort()[:1]]
            ci = c25.iloc[(c25["_d"] - 0.25).abs().argsort()[:1]]
            S.skew25 = float((pi["_iv"].iloc[0] - ci["_iv"].iloc[0]) * 100)
        # nearest-expiry straddle (expected move to that expiry)
        e0 = exp_dte.index.min()
        s0 = c[c["expiry"] == e0]
        k0 = s0.iloc[(s0["strike"] - spot).abs().argsort()[:1]]["strike"]
        if len(k0):
            pair = s0[s0["strike"] == float(k0.iloc[0])]
            mids = ((pair["bid"] + pair["ask"]) / 2).where(pair["ask"] > 0, pair["last"])
            if len(pair) == 2 and mids.notna().all():
                S.straddle_pct = float(mids.sum() / spot * 100)
                S.straddle_exp = pd.Timestamp(e0).strftime("%m/%d")

    # ---- put/call ----
    S.call_vol, S.put_vol = float(vol[is_call].sum()), float(vol[~is_call].sum())
    S.pc_vol = S.put_vol / S.call_vol if S.call_vol > 0 else np.nan
    coi, poi = float(oi[is_call].sum()), float(oi[~is_call].sum())
    S.pc_oi = poi / coi if coi > 0 else np.nan

    # ---- unusual activity (today's volume vs open interest, premium) ----
    mid = ((c["bid"] + c["ask"]) / 2).where(c["ask"] > 0, c["last"]).fillna(c["last"]).to_numpy(float)
    prem = vol * np.nan_to_num(mid) * 100
    flag = (vol >= 300) & (prem >= uoa_min_premium) & ((vol > oi) | ((oi == 0) & (vol >= 1000)))
    rows = []
    for i in np.flatnonzero(flag):
        r = c.iloc[i]
        side = trade_side(r.get("last", np.nan), r.get("bid", np.nan), r.get("ask", np.nan))
        rows.append(dict(sym=r["sym"], label=contract_label(r), type=r["type"], strike=float(r["strike"]),
                         expiry=r["expiry"], vol=int(vol[i]), oi=int(oi[i]),
                         ratio=(vol[i] / oi[i]) if oi[i] > 0 else np.inf, premium=float(prem[i]),
                         side=side, iv=float(iv[i] * 100), delta=float(delta[i]),
                         last_t=r.get("last_t", None)))
    rows.sort(key=lambda d: -d["premium"])
    S.uoa = rows
    S.uoa_count = len(rows)
    if rows:
        t = rows[0]
        side = {1: "bought (ask)", -1: "sold (bid)", 0: "mid"}[t["side"]]
        S.uoa_top = (f"Biggest: {t['label']} · {t['vol']:,} vs OI {t['oi']:,} · {_fmt_money(t['premium'])} "
                     f"premium · last trade {side}")
    return S


_STEADY: dict = {}      # (key, field) → [shown strike, candidate, times the candidate won in a row]


def steady(S: "OptionsStats", key: str = "") -> "OptionsStats":
    """v6.5.9: walls / biggest strike / flip change on the screen only once the change is real. The chain is
    re-read every few seconds, and when two strikes are close in size the 'top' one swapped back and forth with
    each read — the label jumped, which looked like a big shift when nothing happened. A new strike now replaces
    the shown one when it's the top strike in 2 reads in a row, or is clearly bigger (≥ 15%) than the shown
    strike right now. The flip moves when it has shifted by more than ~0.1% of price or held its new spot for
    2 reads. The gamma per strike itself is never changed: only which strike gets the label."""
    try:
        K = np.asarray(S.strikes, float)
        if not K.size or not np.isfinite(S.spot):
            return S
        cg, pg_ = np.asarray(S.call_gex, float), np.asarray(S.put_gex, float)
        size = {"call_wall": cg, "put_wall": -pg_, "abs_gamma": np.abs(cg) + np.abs(pg_)}
        key = key or S.symbol
        for f, arr in size.items():
            new = float(getattr(S, f, np.nan))
            st = _STEADY.get((key, f))
            if not np.isfinite(new):
                continue
            if st is None or not np.isfinite(st[0]) or abs(st[0] / S.spot - 1) > 0.05:
                _STEADY[(key, f)] = [new, new, 0]
                continue
            shown = st[0]
            if new == shown:
                st[1], st[2] = shown, 0
                continue
            j_new, j_old = np.flatnonzero(K == new), np.flatnonzero(K == shown)
            v_new = float(arr[j_new[0]]) if j_new.size else np.nan
            v_old = float(arr[j_old[0]]) if j_old.size else 0.0
            st[2] = st[2] + 1 if st[1] == new else 1
            st[1] = new
            if st[2] >= 2 or not (v_old > 0) or (np.isfinite(v_new) and v_new >= 1.15 * v_old):
                st[0], st[2] = new, 0
            else:
                setattr(S, f, shown)
        z = float(S.zero_gamma)
        if np.isfinite(z):
            st = _STEADY.get((key, "zero_gamma"))
            if st is None or not np.isfinite(st[0]) or abs(z / st[0] - 1) > 0.001:
                if st is not None and np.isfinite(st[0]) and abs(z / st[0] - 1) <= 0.01 and \
                        not (np.isfinite(st[1]) and abs(z / st[1] - 1) <= 0.001):
                    st[1] = z                               # first read at the new spot: wait for a second
                    S.zero_gamma = st[0]
                else:
                    _STEADY[(key, "zero_gamma")] = [z, z, 0]
            else:
                S.zero_gamma = st[0]
            if np.isfinite(S.zero_gamma) and S.zero_gamma > 0:
                S.flip_pct = (S.spot / S.zero_gamma - 1) * 100
    except Exception:  # noqa: BLE001
        pass
    return S


def realized_vol(daily: pd.DataFrame, n: int = 20) -> float:
    if daily is None or len(daily) < n + 2:
        return np.nan
    r = np.diff(np.log(daily["close"].to_numpy(float)[-(n + 1):]))
    return float(np.std(r, ddof=1) * np.sqrt(252))


def hedge_flow(delta: float, size: float, side: int, spot: float) -> float:
    """Estimated dealer hedge in $ for one option trade (HIRO-style): customer buys a call -> dealer
    short call -> buys stock (+); customer buys a put -> dealer sells stock (−). Mid trades: 0."""
    return side * delta * size * 100 * spot


fmt_money = _fmt_money


# --------------------------------------------------------------------------------- v3.4.1: calendarized gamma map
_HOL = {"2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
        "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24"}


def gamma_map(chain: pd.DataFrame, spot: float, now: pd.Timestamp | None = None, days: int = 20, n_levels: int = 81,
              band: float | None = None, atm_iv: float | None = None):
    """Dealer gamma ($ per 1% move) at hypothetical prices (rows) for each coming trading day (columns): on day d
    only the options still alive count, each with its remaining time. Dealer convention as elsewhere (calls +,
    puts −). The price band defaults to ±1σ of the move implied over the whole horizon (3%–20%), so the map covers
    where price can realistically get to, not ±20% of nothing.
    Returns (dates, levels, Z [levels × dates], flips [nearest flip per day or nan]) or None."""
    if chain is None or chain.empty or not np.isfinite(spot) or spot <= 0:
        return None
    now = now or pd.Timestamp.now(tz=ET)
    c = chain[(chain["expiry"] >= now - pd.Timedelta(hours=1)) & (chain["oi"].fillna(0) > 0)]
    if c.empty:
        return None
    K = c["strike"].to_numpy(float)
    oi = c["oi"].to_numpy(float)
    sign = np.where((c["type"] == "C").to_numpy(), 1.0, -1.0)
    iv = c["iv"].to_numpy(float).copy()
    iv = np.where(np.isfinite(iv) & (iv > 0.01) & (iv < 5), iv, np.nan)
    med = float(np.nanmedian(iv)) if np.isfinite(iv).any() else 0.4
    iv = np.where(np.isfinite(iv), iv, med)
    t_exp = ((c["expiry"] - now).dt.total_seconds() / (365.0 * 86400)).to_numpy(float)
    dates, d = [], now.normalize()
    while len(dates) < days:
        if d.weekday() < 5 and str(d.date()) not in _HOL:
            dates.append(d)
        d += pd.Timedelta(days=1)
    if band is None:
        vol = (atm_iv / 100) if atm_iv and np.isfinite(atm_iv) and atm_iv > 0 else med
        band = float(np.clip(vol * np.sqrt(days / 252), 0.03, 0.20))
    levels = np.linspace(spot * (1 - band), spot * (1 + band), n_levels)
    Z = np.zeros((n_levels, len(dates)))
    for j, d in enumerate(dates):
        el = max(0.0, (d + pd.Timedelta(hours=9.5) - now).total_seconds()) / (365.0 * 86400) if j else 0.0
        alive = t_exp - el > 0
        if not alive.any():
            continue
        Tj = np.clip(t_exp[alive] - el, 1 / (365 * 24), None)
        Kj, ivj, sj, oij = K[alive], iv[alive], sign[alive], oi[alive]
        g = bs.gamma_only(levels[:, None], Kj[None, :], Tj[None, :], ivj[None, :])
        Z[:, j] = (sj[None, :] * g * oij[None, :]).sum(axis=1) * 100 * levels * levels * 0.01
    flips = np.array([_flip_near(levels, Z[:, j], spot) for j in range(len(dates))])
    return dates, levels, Z, flips


def near_term_share(chain: pd.DataFrame, spot: float, now: pd.Timestamp | None = None):
    """v3.7.1: share of the dealer gamma at the current price that comes from options expiring today and by this
    Friday. High = the pin / acceleration is short-lived (it fades after that expiry). → (today, week) or None."""
    if chain is None or chain.empty or not np.isfinite(spot) or spot <= 0:
        return None
    now = now or pd.Timestamp.now(tz=ET)
    c = chain[(chain["expiry"] >= now - pd.Timedelta(hours=1)) & (chain["oi"].fillna(0) > 0)]
    if c.empty:
        return None
    iv = c["iv"].to_numpy(float)
    iv = np.where(np.isfinite(iv) & (iv > 0.01) & (iv < 5), iv,
                  float(np.nanmedian(iv)) if np.isfinite(iv).any() else 0.4)
    T = np.clip(((c["expiry"] - now).dt.total_seconds() / (365.0 * 86400)).to_numpy(float), 1 / (365 * 24), None)
    g = np.abs(bs.gamma_only(spot, c["strike"].to_numpy(float), T, iv) * c["oi"].to_numpy(float))
    tot = float(g.sum())
    if tot <= 0:
        return None
    ed = c["expiry"].dt.tz_convert(ET).dt.date if c["expiry"].dt.tz is not None else c["expiry"].dt.date
    fri = (now + pd.Timedelta(days=(4 - now.weekday()) % 7)).date()
    today = (ed == now.date()).to_numpy()
    week = (ed <= fri).to_numpy()
    return float(g[today].sum() / tot), float(g[week].sum() / tot)


def _flip_near(levels, z, spot):
    s = np.sign(z)
    cr = np.flatnonzero(np.diff(s) != 0)
    if not cr.size:
        return np.nan
    zs = [levels[i] - z[i] * (levels[i + 1] - levels[i]) / (z[i + 1] - z[i]) for i in cr]
    return float(min(zs, key=lambda x: abs(x - spot)))


def strongest_strike(K, net, spot, em_pct=None):
    """v5.2: the strike with the most dealer gamma within about one day's expected move (a real strike, at the
    price now). → (strike, net $, share of nearby gamma) or None."""
    K, net = np.asarray(K, float), np.asarray(net, float)
    if not len(K) or not np.isfinite(spot) or spot <= 0:
        return None
    em = (em_pct or 0) / 100
    w = min(max(em if np.isfinite(em) and em > 0 else 0.01, 0.0075), 0.03)
    near = (np.abs(K / spot - 1) <= w) & np.isfinite(net)
    if not near.any():
        return None
    i = int(np.argmax(np.abs(net[near])))
    tot = float(np.abs(net[near]).sum()) or 1.0
    return float(K[near][i]), float(net[near][i]), float(abs(net[near][i]) / tot)


def magnets(K, net, spot, em_pct=None) -> dict:
    """v5.2: the pin (biggest strike within ~1 day's move) and the next big strike above and below it (within ~2
    days' moves, capped at 6%). Real strikes only, and only real peaks: a strike whose gamma is bigger than both
    neighbours' (never the edge of a search window). → {'pin'|'up'|'down': (strike, net $)}; 'em' = the move in %."""
    K, net = np.asarray(K, float), np.asarray(net, float)
    out = {}
    if len(K) < 3 or not np.isfinite(spot) or spot <= 0:
        return out
    o = np.argsort(K)
    K, net = K[o], np.nan_to_num(net[o])
    em = (em_pct or 0) / 100
    em = em if np.isfinite(em) and em > 0 else 0.01
    out["em"] = em * 100
    a = np.abs(net)
    peak = np.r_[False, (a[1:-1] >= a[:-2]) & (a[1:-1] >= a[2:]), False] & (a > 0)
    w1 = min(max(em, 0.0075), 0.03)
    near = (np.abs(K / spot - 1) <= w1) & peak
    if near.any():
        i = np.flatnonzero(near)[int(np.argmax(a[near]))]
        out["pin"] = (float(K[i]), float(net[i]))
    pin = out.get("pin", (spot, 0))[0]
    w2 = min(max(2 * em, 0.015), 0.06)
    inwin = (np.abs(K / spot - 1) <= w2) & peak                # v5.6.9: the yardstick for magnet strength
    out["ref"] = float(a[inwin].max()) if inwin.any() else float(a.max() if len(a) else 0.0)
    for key, m in (("up", (K > max(pin, spot)) & (K <= spot * (1 + w2))),
                   ("down", (K < min(pin, spot)) & (K >= spot * (1 - w2)))):
        m = m & peak
        if m.any():
            i = np.flatnonzero(m)[int(np.argmax(a[m]))]
            if a[i] >= 0.25 * (abs(out.get("pin", (0, 0))[1]) or a[i]):     # skip trivial bumps
                out[key] = (float(K[i]), float(net[i]))
    return out


def magnet_strength(v: float, ref: float) -> tuple[str, float]:
    """v5.6.9: how strong a gamma magnet is: its |gamma| vs the biggest strike within ~2 days' moves.
    → ('strong' ≥ 60% / 'medium' 30–60% / 'weak' < 30%, share)."""
    sh = abs(v) / ref if ref and np.isfinite(ref) and ref > 0 else np.nan
    if not np.isfinite(sh):
        return "", np.nan
    return ("strong" if sh >= 0.6 else "medium" if sh >= 0.3 else "weak"), float(min(sh, 1.0))


def _mag_tag(v: float, ref: float) -> str:
    lab, sh = magnet_strength(v, ref)
    if not lab:
        return ""
    return f"<b>{lab}</b> {sh * 100:.0f}%, {_fmt_money(abs(v))}/1%"


def magnets_text(mg: dict, spot: float) -> str:
    """v5.7 wording: a strike where dealers are LONG gamma is a 'magnet' / 'pin' (their hedging pulls price toward
    it and holds it); one where they're SHORT gamma is a 'fast zone' (their hedging pushes price through it).
    'Pin now 350 (+0.2%, strong 100%, $1.2B/1%) · next magnet up 357.50 (…) · next fast zone down 340 (…)'.
    Strength = the strike's gamma vs the biggest strike within ~2 days' moves (strong / medium / weak)."""
    if not mg:
        return ""
    em = mg.get("em", np.nan)
    ref = mg.get("ref", np.nan)
    bits = []
    if "pin" in mg:
        k, v = mg["pin"]
        tg = _mag_tag(v, ref)
        d = (k / spot - 1) * 100
        if v > 0:
            bits.append(f"pin now <b>{k:,.2f}</b> ({d:+.2f}%" + (f", {tg}" if tg else "") + ")")
        else:
            bits.append(f"fast zone at <b>{k:,.2f}</b> ({d:+.2f}%" + (f", {tg}" if tg else "")
                        + ": dealers short it, price tends to move through it, not stick)")
    for key, side in (("up", "up"), ("down", "down")):
        if key in mg:
            k, v = mg[key]
            d = (k / spot - 1) * 100
            tail = (f", beyond today's ±{em:.1f}%: more a multi-day level" if np.isfinite(em) and abs(d) > em else
                    ", within today's implied move")
            word = f"next magnet {side}" if v > 0 else f"next fast zone {side}"
            tg = _mag_tag(v, ref)
            bits.append(f"{word} <b>{k:,.2f}</b> ({d:+.2f}%" + (f", {tg}" if tg else "") + f"{tail})")
    return " · ".join(bits)


def gamma_map_read(dates, levels, Z, flips, spot, em_pct=None, strike_gex=None) -> list[str]:
    """Plain-words takeaways: long/short gamma now and the flip, the cushion below (if any), where the gamma that
    matters sits (within ~2 daily moves), expiry cliffs, and how the flip moves after them."""
    out = []
    if Z is None or not len(dates):
        return out
    z0, zf = Z[:, 0], flips[0]
    at = float(np.interp(spot, levels, z0))
    if at >= 0:
        out.append(f"At {spot:,.2f} dealers are <b>long gamma</b>: moves tend to get damped"
                   + (f" unless price crosses the flip at <b>{zf:,.2f}</b> ({(zf / spot - 1) * 100:+.1f}%)."
                      if np.isfinite(zf) else "."))
    else:
        out.append(f"At {spot:,.2f} dealers are <b>short gamma</b>: moves tend to run"
                   + (f"; the flip is <b>{zf:,.2f}</b> ({(zf / spot - 1) * 100:+.1f}%)"
                      + (": above it moves calm down." if zf > spot else ": below it moves calm down.")
                      if np.isfinite(zf) else "."))
        below = (levels < spot) & (z0 > 0)
        if below.any():
            fl = float(levels[below].max())
            out.append(f"First long-gamma cushion below: <b>{fl:,.2f}</b> ({(fl / spot - 1) * 100:+.1f}%), where a "
                       "selloff would likely slow.")
        else:
            out.append("No long-gamma cushion below on the map: a selloff has nothing in the positioning to slow it.")
    # where the gamma that matters sits: within ~2 daily moves of price, next 5 days
    em = (em_pct or 0) / 100 or (levels[-1] / spot - 1) / 4
    near = np.abs(levels / spot - 1) <= max(2 * em, 0.01)
    # v5.2: the strongest STRIKE near price (was: the biggest point of the hypothetical-price curve within ±2
    # moves, which landed on the window's edge, e.g. 7,526.52 / 718.40: not a strike, not a real concentration)
    mg_ = magnets(*strike_gex, spot, em_pct) if strike_gex is not None else {}
    ss = strongest_strike(*strike_gex, spot, em_pct) if strike_gex is not None and "pin" not in mg_ else None
    if ss is not None:
        k, v, sh = ss
        out.append(f"Biggest strike near price (within ~1 day's move): <b>{k:,.2f}</b> "
                   f"({(k / spot - 1) * 100:+.2f}%, {sh * 100:.0f}% of the gamma there): "
                   + ("dealers long it: a pin / magnet" if v > 0 else "dealers short it: price can move fast through it")
                   + ".")
    if strike_gex is not None:                     # v5.2: and where price goes if it leaves the pin
        mt = magnets_text(mg_, spot)
        if mt:
            out.append("Magnets: " + mt + ".")
    # expiry cliffs + what the flip does after each
    tot = np.abs(Z[near]).sum(axis=0) if near.any() else np.abs(Z).sum(axis=0)
    n_cliff = 0
    for j in range(1, min(len(dates), 6)):           # v3.7.2: only big roll-offs in the next ~5 sessions
        if tot[j - 1] > 0 and tot[j] < 0.6 * tot[j - 1]:
            f0, f1 = flips[j - 1], flips[j]
            shift = ""
            if np.isfinite(f0) and np.isfinite(f1) and abs(f1 - f0) / spot > 0.002:
                shift = f"; the flip moves from <b>{f0:,.2f}</b> to <b>{f1:,.2f}</b>"
            elif np.isfinite(f0) and not np.isfinite(f1):
                shift = "; the flip disappears from the map"
            out.append(f"Expiry cliff after <b>{dates[j - 1]:%a %b %d}</b>: {100 * (1 - tot[j] / tot[j - 1]):.0f}% of "
                       f"the gamma near price expires{shift}; pins and walls weaken after it.")
            n_cliff += 1
            if n_cliff >= 2:
                break
    # regime change without a cliff: does price's own gamma sign flip within the horizon?
    sig = np.sign([np.interp(spot, levels, Z[:, j]) for j in range(len(dates))])
    ch = np.flatnonzero(sig[1:] != sig[0])
    if ch.size and int(ch[0]) + 1 <= 5:
        j = int(ch[0]) + 1
        out.append(f"If price stays at {spot:,.2f}, it turns <b>{'long' if sig[j] > 0 else 'short'} gamma</b> from "
                   f"{dates[j]:%a %b %d}.")
    return out
