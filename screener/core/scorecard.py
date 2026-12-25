"""v4.1 scorecard: how each kind of signal has done, read from signals.csv (and backtest_signals.csv if asked).

"Right" = price moved the signal's way after N minutes (ret_<N> > 0). Split by:
  * the kind of day when it fired (mkt_day_type: trend up / trend down / rotation; SPY's read)
  * the trend NOW when it fired (trend_now, v4.1) — with it / against it / mixed
  * the signal's level (alert / list / quiet) — are the pop-ups really the better ones?
And EGO's change: signals with EGO turning their way vs against, and the logged "EGO turning" signals themselves.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

H = ("5m", "15m", "30m")


def _legacy_family(src, sig, side):
    """A family for rows logged before v4.1 (no sig_rule)."""
    s = str(sig or "")
    src = str(src or "")
    u = s.upper()
    if src == "options":
        return "options"
    if src == "plan":
        return "plan"
    if src == "zone":
        stage = ("held" if "held" in s else "retest" if "retested" in s else "reclaimed" if "reclaimed" in s else
                 "broken" if "broken" in s else "accepted" if "accepted" in s else "info")
        if stage == "held":
            return "zone_support_held" if side > 0 else "zone_resist_held"
        if stage in ("retest", "reclaimed"):
            return "zone_retest"
        if stage in ("broken", "accepted"):
            return "zone_broken"
        return "zone_info"
    if src == "breakout":
        return "bo_forming" if "forming" in s else "bo_outcome"
    if src == "action":
        if "FAILED ORB" in u:
            return "act_failed_orb"
        if "VWAP LOSS" in u:
            return "act_short_vwap_loss"
        if "VWAP RECLAIM" in u:
            return "act_buy_vwap_reclaim"
        if "TREND BUY" in u:
            return "act_trend_buy"
        if "POC" in u or "SWEEP" in u:
            return "act_quiet"
        return "act_other"
    if "order flow" in s or "darkpool" in s or "dark-pool" in s or "absorb" in s or "trapped" in s:
        return "orderflow"
    m = re.search(r"crossing (ORH|ORL|IBH|IBL|PDH|PDL|PMH|PML)", s)
    if m:
        g = m.group(1)[:2]
        return {"OR": "cross_or", "IB": "cross_ib_pd", "PD": "cross_ib_pd", "PM": "cross_pm"}[g]
    if "held above" in s or "held below" in s or ": failed" in s:
        return "cross_outcome"
    if "VWAP" in s:
        return "vwap_note"
    if "EMA" in s or "Div" in s:
        return "ema_div"
    if "Spike" in s or "Flush" in s:
        return "spike"
    if "Stretch" in s or "oversold" in s or "overbought" in s:
        return "stretch"
    if "entering the" in s and "zone" in s:
        return "zone_info"
    if "Γ" in s or "gamma" in s.lower():
        return "gamma"
    if "followup" in s.lower() or "follow-up" in s.lower() or "DISPROVEN" in s or "CONFIRMED" in s:
        return "followup"
    return "other"


def load(path: Path, include_backtest=False) -> pd.DataFrame:
    frames = []
    for p in [Path(path)] + ([Path(path).with_name("backtest_signals.csv")] if include_backtest else []):
        if p.exists():
            try:
                d = pd.read_csv(p, low_memory=False)
                from .actions import drop_shadows
                d = drop_shadows(d).copy()
                d["origin"] = "backtest" if "backtest" in p.name else "live"
                frames.append(d)
            except Exception:  # noqa: BLE001
                pass
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    sd = pd.to_numeric(df.get("side"), errors="coerce")
    df = df[sd.isin([1, -1])].copy()
    df["sd"] = pd.to_numeric(df["side"], errors="coerce").astype(int)
    for h in H + ("1h",):
        c = f"ret_{h}"
        df[h] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    rule = df["sig_rule"].astype(str) if "sig_rule" in df.columns else pd.Series("", index=df.index)
    rule = rule.where(~rule.isin(["", "nan", "None"]), "")
    leg = [_legacy_family(a, b, c) for a, b, c in zip(df.get("source", ""), df.get("signal", ""), df["sd"])]
    df["fam"] = np.where(rule != "", rule, leg)
    df["day"] = df["mkt_day_type"].astype(str) if "mkt_day_type" in df.columns else ""
    df["day"] = df["day"].where(df["day"].isin(["trend up", "trend down", "rotation"]), "")
    tn = df["trend_now"].astype(str) if "trend_now" in df.columns else pd.Series("", index=df.index)
    tdir = np.where(tn.isin(["up", "lean up"]), 1, np.where(tn.isin(["down", "lean down"]), -1, 0))
    df["now_rel"] = np.where(tn.isin(["", "nan"]), "", np.where(tdir == 0, "mixed",
                                                              np.where(tdir == df["sd"], "with", "against")))
    tday = np.where(df["day"] == "trend up", 1, np.where(df["day"] == "trend down", -1, 0))
    df["day_rel"] = np.where(df["day"] == "rotation", "rotation",
                             np.where(tday == 0, "", np.where(tday == df["sd"], "with trend day", "against trend day")))
    e5 = pd.to_numeric(df["ego_d5"], errors="coerce") if "ego_d5" in df.columns else pd.Series(np.nan, index=df.index)
    e15 = pd.to_numeric(df["ego_d15"], errors="coerce") if "ego_d15" in df.columns else pd.Series(np.nan,
                                                                                                   index=df.index)
    e = e5.where(e5.notna(), e15)
    al = e * df["sd"]
    df["ego_rel"] = np.select([al >= 20, al >= 8, al <= -8, al.abs() < 8],
                              ["EGO with it, fast (≥20)", "EGO with it (8–20)", "EGO against it (≤−8)", "EGO flat"],
                              default="")
    df["level"] = df["sig_level"].astype(str) if "sig_level" in df.columns else ""
    df["level"] = df["level"].where(df["level"].isin(["alert", "list", "quiet"]), "")
    df["s30"] = pd.to_numeric(df["stop30"], errors="coerce") if "stop30" in df.columns else np.nan
    df["date"] = df["date"].astype(str)
    return df


def _stats(g: pd.DataFrame) -> dict:
    out = {"n": len(g)}
    for h in H:
        v = g[h].dropna()
        out[h] = round((v > 0).mean() * 100) if len(v) else np.nan
    v = g["15m"].dropna()
    out["avg15"] = round(v.mean(), 2) if len(v) else np.nan
    s = g["s30"].dropna()
    out["stop30"] = round(s.mean() * 100) if len(s) else np.nan
    return out


def by_family(df: pd.DataFrame, min_n=5) -> pd.DataFrame:
    rows = []
    for fam, g in df.groupby("fam"):
        if len(g) < min_n:
            continue
        d = {"signal": fam, **_stats(g)}
        for k, sub in (("trend day (with)", g[g.day_rel == "with trend day"]),
                       ("trend day (against)", g[g.day_rel == "against trend day"]),
                       ("rotation day", g[g.day_rel == "rotation"]),
                       ("now: with", g[g.now_rel == "with"]), ("now: against", g[g.now_rel == "against"])):
            v = sub["15m"].dropna()
            d[k] = f"{round((v > 0).mean() * 100)}% ({len(v)})" if len(v) >= 3 else ""
        rows.append(d)
    return pd.DataFrame(rows).sort_values("15m", ascending=False) if rows else pd.DataFrame()


def by_col(df: pd.DataFrame, col: str, order=None) -> pd.DataFrame:
    rows = []
    keys = order or sorted(k for k in df[col].dropna().unique() if k)
    for k in keys:
        g = df[df[col] == k]
        if len(g):
            rows.append({col: k, **_stats(g)})
    return pd.DataFrame(rows)


def ego_turns(df: pd.DataFrame) -> pd.DataFrame:
    g = df[df["fam"] == "ego_turn"]
    if g.empty:
        return pd.DataFrame()
    g = g.copy()
    g["speed"] = np.where(g["signal"].astype(str).str.contains(r"[+-](?:[2-9]\d|\d{3})/5m"), "fast (≥20/5m)",
                          "steady (10–19/5m)")
    return by_col(g, "speed", ["steady (10–19/5m)", "fast (≥20/5m)"])
