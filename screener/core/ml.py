"""v5.1: a machine-learning model of 1-hour win odds (display only; Settings → Plan rules → 'ml_model').

What it is: logistic regression (plain numpy) on ~50 features the app logs with every signal: where price sits vs
VWAP, relative strength, momentum, time of day, the market's state, the signal's type and the rules' confidence.
The label: did the signal's direction win after 1 hour (ret_1h > 0).

What it learns from: your live signal log (signals.csv, once each signal's 1-hour result is in), every backtest
(archived to ml_data/ when it finishes), files you add (old Backtest.xlsx / signals.csv), and a starting set from your
Mar–Dec 2026 backtests.

How it improves: Train (Settings ▾ → ML model, or by itself once a day after the close) builds a challenger and
tests it on signals it never saw; it replaces the current model only if it scores better on the same signals. It
never changes a rule: the report says what it found, and you decide.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TARGET = "ret_1h"
LAM = 100.0                      # ridge strength (more = simpler model; chosen out of sample on your backtests)
MIN_ROWS = 800
ACCEPT_AUC = 0.52                # a first model must at least beat a coin flip on unseen signals
NUM = ["vix_chg", "opex_days", "flow15", "flow_score", "open_range_x", "mom_accel", "rs_bench", "run_atr",
       "since_break_min", "day_atr_used", "mkt_tilt", "rsi_d", "rsi_5m", "vwap_sigma", "rvol", "hurst", "eff_ratio",
       "volx", "flip_pct", "pc", "conf_raw", "ego", "poc_atr", "same_n", "opp_n", "ego_d15", "ego_d1d", "ego_open",
       "chg_today", "chg_week", "chg_month", "cvd_pct", "stretch", "trend", "mom", "in_play", "flips",
       "with_day", "upvol30"]
SIGNED = {"vwap_sigma", "rs_bench", "chg_today", "chg_week", "chg_month", "mom", "ego", "ego_d15", "ego_d1d",
          "ego_open", "flow15", "flow_score", "cvd_pct", "mom_accel", "stretch", "mkt_tilt", "run_atr"}
CAT = ["source", "confidence", "regime", "mom_state", "signal_type", "dtype"]
TBUCKETS = [(570, 630, "t_open"), (630, 690, "t_am"), (690, 780, "t_mid"), (780, 870, "t_pm"), (870, 960, "t_late")]
KEEP_COLS = ["time", "symbol", "signal", "side", "session", "ret_15m", TARGET] + NUM + CAT
FRIENDLY = {
    "long": "a buy (vs a short)", "t_open": "the first hour (9:30–10:30)", "t_am": "10:30–11:30",
    "t_mid": "midday (11:30–13:00)", "t_pm": "13:00–14:30", "t_late": "late day (after 14:30)",
    "vwap_sigma": "price stretched from VWAP in the trade's direction", "rs_bench": "relative strength the trade's way",
    "chg_today": "already moved the trade's way today", "chg_week": "moved the trade's way this week",
    "chg_month": "moved the trade's way this month", "mom": "momentum the trade's way",
    "mom_accel": "momentum speeding up the trade's way", "ego": "EGO the trade's way",
    "ego_d15": "EGO rising the trade's way (15 min)", "ego_d1d": "EGO change over the day, the trade's way",
    "ego_open": "EGO since the open, the trade's way", "flow15": "order flow the trade's way (15 min)",
    "flow_score": "flow score the trade's way", "cvd_pct": "buying − selling the trade's way",
    "stretch": "stretch the trade's way", "mkt_tilt": "SPY/QQQ leaning the trade's way",
    "run_atr": "the move already run (ATRs)", "rsi_d": "daily RSI", "rsi_5m": "5-min RSI", "rvol": "relative volume",
    "hurst": "trendiness (Hurst)", "eff_ratio": "clean trend (efficiency)", "volx": "volume expansion",
    "day_atr_used": "share of the day's range used", "since_break_min": "minutes since the break",
    "open_range_x": "opening-range size", "vix_chg": "VIX change", "opex_days": "days to options expiry",
    "flip_pct": "distance to the gamma flip", "pc": "put/call", "conf_raw": "rules' confidence points",
    "poc_atr": "distance to the volume POC", "same_n": "other signals the same way (5 min)",
    "opp_n": "signals the other way (5 min)", "trend": "trend score", "in_play": "in play",
    "flips": "the ticker's action changing a lot today (chop)",
    "with_day": "trading with the day type's direction", "upvol30": "share of volume on up candles (30 min)",
}


def _paths():
    from .. import paths
    d = Path(paths.DATA)
    return d, d / "ml_model.json", d / "ml_data"


# ------------------------------------------------------------------------------------------------ features
def _minutes(t: pd.Series) -> pd.Series:
    """Logged times are Eastern clock times (no zone)."""
    tt = pd.to_datetime(t, errors="coerce")
    try:
        if getattr(tt.dt, "tz", None) is not None:
            tt = tt.dt.tz_convert("America/New_York").dt.tz_localize(None)
    except Exception:  # noqa: BLE001
        pass
    return tt.dt.hour * 60 + tt.dt.minute


def features(d: pd.DataFrame, cats: dict | None = None) -> pd.DataFrame:
    side = pd.to_numeric(d["side"], errors="coerce").fillna(0)
    mins = _minutes(d["time"])
    X = {"long": (side > 0).astype(float)}
    for lo, hi, nm in TBUCKETS:
        X[nm] = ((mins >= lo) & (mins < hi)).astype(float)
    for c in NUM:
        v = pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)
        X[c] = v * side if c in SIGNED else v
    for c in CAT:
        vals = d[c].astype(str) if c in d else pd.Series("nan", index=d.index)
        keep = cats[c] if cats is not None else list(vals[vals != "nan"].value_counts().index[:12])
        for k in keep:
            X[f"{c}={k}"] = (vals == k).astype(float)
    return pd.DataFrame(X, index=d.index)


def _fit(Z, y, lam=LAM, iters=60):
    n, p = Z.shape
    Xb = np.hstack([np.ones((n, 1)), Z])
    b = np.zeros(p + 1)
    reg = lam * np.r_[0.0, np.ones(p)]
    for _ in range(iters):                     # Newton steps (exact ridge logistic regression)
        pr = 1 / (1 + np.exp(-np.clip(Xb @ b, -30, 30)))
        g = Xb.T @ (pr - y) + reg * b
        H = (Xb * (pr * (1 - pr))[:, None]).T @ Xb + np.diag(reg + 1e-9)
        st = np.linalg.solve(H, g)
        b -= st
        if np.abs(st).max() < 1e-7:
            break
    return b


def auc(y, s) -> float:
    y, s = np.asarray(y), np.asarray(s)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class Model:
    def __init__(self, spec: dict):
        self.spec = spec
        self.cols = spec["cols"]
        self.med = np.array([spec["median"][c] for c in self.cols])
        self.mu = np.array([spec["mu"][c] for c in self.cols])
        self.sd = np.array([spec["sd"][c] for c in self.cols])
        self.b = np.array(spec["coef"])

    def matrix(self, d: pd.DataFrame) -> np.ndarray:
        X = features(d, self.spec["cats"]).reindex(columns=self.cols)
        A = X.to_numpy(float)
        A = np.where(np.isfinite(A), A, self.med)
        return np.clip((A - self.mu) / self.sd, -5, 5)

    def proba_row(self, row: dict) -> float:
        """One logged row, without pandas (fast: used live for every signal)."""
        side = float(row.get("side") or 0)
        try:
            ts = str(row.get("time", ""))
            mins = int(ts[11:13]) * 60 + int(ts[14:16])
        except Exception:  # noqa: BLE001
            mins = -1
        f = {"long": 1.0 if side > 0 else 0.0}
        for lo, hi, nm in TBUCKETS:
            f[nm] = 1.0 if lo <= mins < hi else 0.0
        for c in NUM:
            try:
                v = float(row.get(c))
            except (TypeError, ValueError):
                v = float("nan")
            f[c] = v * side if c in SIGNED else v
        for c in CAT:
            val = str(row.get(c))
            for k in self.spec["cats"].get(c, []):
                f[f"{c}={k}"] = 1.0 if val == k else 0.0
        a = np.array([f.get(c, np.nan) for c in self.cols], float)
        a = np.where(np.isfinite(a), a, self.med)
        z = np.clip((a - self.mu) / self.sd, -5, 5)
        return float(1 / (1 + np.exp(-np.clip(self.b[0] + z @ self.b[1:], -30, 30))))

    def proba(self, d: pd.DataFrame) -> np.ndarray:
        Z = self.matrix(d)
        return 1 / (1 + np.exp(-np.clip(self.b[0] + Z @ self.b[1:], -30, 30)))


def _build(d: pd.DataFrame, y: np.ndarray) -> dict:
    X = features(d)
    cats = {c: [k.split("=", 1)[1] for k in X.columns if k.startswith(c + "=")] for c in CAT}
    cols = [c for c in X.columns if X[c].notna().mean() > 0.6 and X[c].nunique(dropna=True) > 1]
    X = X[cols]
    med = X.median().fillna(0)
    Xf = X.fillna(med)
    mu, sd = Xf.mean(), Xf.std().replace(0, 1).fillna(1)
    Z = ((Xf - mu) / sd).clip(-5, 5).to_numpy(float)
    b = _fit(Z, y)
    return {"cols": cols, "cats": cats, "median": med.to_dict(), "mu": mu.to_dict(), "sd": sd.to_dict(),
            "coef": [float(v) for v in b]}


# ------------------------------------------------------------------------------------------------ data
def seed_once():
    """First run: copy the starting set (your Mar–Dec 2026 backtests) into ml_data/."""
    _d, _m, md = _paths()
    md.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).with_name("ml_seed.csv.gz")
    dst = md / "seed_backtests_2026.csv.gz"
    if src.exists() and not dst.exists():
        shutil.copy2(src, dst)


def archive_backtest(csv_path: Path, dest: Path | None = None) -> Path | None:
    """Keep every finished backtest for training (only the columns the model uses: small)."""
    try:
        md = Path(dest) if dest else _paths()[2]
        md.mkdir(parents=True, exist_ok=True)
        d = pd.read_csv(csv_path, low_memory=False)
        d = d[[c for c in KEEP_COLS if c in d.columns]]
        if d.empty:
            return None
        lo, hi = str(d["time"].min())[:10], str(d["time"].max())[:10]
        out = md / f"backtest_{lo}_to_{hi}_{time.strftime('%Y%m%d-%H%M%S')}.csv.gz"
        d.to_csv(out, index=False, compression="gzip")
        return out
    except Exception:  # noqa: BLE001
        log.exception("ml archive")
        return None


def add_files(files: list[str]) -> list[str]:
    """Old Backtest.xlsx (its Signals sheet) or signals csv files → ml_data/ (needed columns only)."""
    _d, _m, md = _paths()
    md.mkdir(parents=True, exist_ok=True)
    out = []
    for f in files:
        p = Path(f)
        try:
            if p.suffix.lower() in (".xlsx", ".xlsm"):
                d = pd.read_excel(p, sheet_name="Signals")
            else:
                d = pd.read_csv(p, low_memory=False)
            if TARGET not in d.columns or "side" not in d.columns:
                out.append(f"{p.name}: skipped (no 1-hour results in it)")
                continue
            d = d[[c for c in KEEP_COLS if c in d.columns]]
            dst = md / f"added_{p.stem}_{time.strftime('%Y%m%d-%H%M%S')}.csv.gz"
            d.to_csv(dst, index=False, compression="gzip")
            out.append(f"{p.name}: {len(d):,} signals added")
        except Exception as e:  # noqa: BLE001
            out.append(f"{p.name}: couldn't read ({e})")
    return out


def load_training() -> pd.DataFrame:
    data, _m, md = _paths()
    seed_once()
    frames = []
    srcs = [data / "signals.csv"] + sorted(p for p in md.glob("*.csv*") if not p.name.startswith("candles_"))
    for p in srcs:
        if not p.exists():
            continue
        try:
            head = pd.read_csv(p, nrows=0).columns
            d = pd.read_csv(p, usecols=[c for c in KEEP_COLS if c in head], low_memory=False)
            d["_file"] = p.name
            frames.append(d)
        except Exception:  # noqa: BLE001
            log.exception("ml load %s", p)
    if not frames:
        return pd.DataFrame()
    A = pd.concat(frames, ignore_index=True)
    A["_t"] = pd.to_datetime(A["time"], errors="coerce")
    A = A.dropna(subset=["_t"])
    A["side"] = pd.to_numeric(A["side"], errors="coerce").fillna(0)
    A[TARGET] = pd.to_numeric(A[TARGET], errors="coerce")
    A = A[(A["side"] != 0) & A[TARGET].notna() & (A.get("session", "RTH").astype(str) != "24/7")]
    A = A.sort_values("_t").drop_duplicates(subset=["symbol", "time", "signal"], keep="last")
    return A.reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ train
_CACHE = {"model": None, "mtime": None}


def load_model() -> Model | None:
    _d, mp, _md = _paths()
    if not mp.exists():
        st = Path(__file__).with_name("ml_starter.json")
        if st.exists():
            try:
                shutil.copy2(st, mp)
            except Exception:  # noqa: BLE001
                return None
        else:
            return None
    try:
        mt = mp.stat().st_mtime
        if _CACHE["model"] is None or _CACHE["mtime"] != mt:
            _CACHE["model"] = Model(json.loads(mp.read_text(encoding="utf-8")))
            _CACHE["mtime"] = mt
        return _CACHE["model"]
    except Exception:  # noqa: BLE001
        log.exception("ml model load")
        return None


def _quint(p, y, r):
    q = pd.qcut(pd.Series(p).rank(method="first"), 5, labels=False)
    return [{"win": float(y[q == k].mean()), "avg": float(np.nanmean(r[q == k])), "n": int((q == k).sum()),
             "p": float(np.mean(p[q == k])), "p_max": float(np.max(p[q == k]))} for k in range(5)]


def train(save=True, progress=None) -> dict:
    """Challenger vs champion. → result dict with 'replaced', metrics and the report text."""
    say = progress or (lambda *_: None)
    say("Loading signals…")
    A = load_training()
    if len(A) < MIN_ROWS:
        return {"ok": False, "msg": f"Only {len(A):,} signals with a 1-hour result so far; the model needs "
                                    f"{MIN_ROWS:,}. Add old backtests (Add training files…) or run a backtest."}
    y = (A[TARGET] > 0).astype(float).to_numpy()
    r = A[TARGET].to_numpy(float)
    old = load_model()
    days = np.sort(A["_t"].dt.normalize().unique())
    through = pd.Timestamp(old.spec.get("trained_through")) if old and old.spec.get("trained_through") else None
    fresh = (A["_t"] > through).to_numpy() if through is not None else np.zeros(len(A), bool)
    fair = through is not None and fresh.sum() >= 300   # both models judged on signals neither has seen
    if fair:
        test, how = fresh, f"the {int(fresh.sum()):,} signals since the current model was trained"
    else:
        cut = days[int(len(days) * 0.8)] if len(days) >= 10 else days[-1]
        test = (A["_t"] >= cut).to_numpy()
        how = f"the most recent {int(test.sum()):,} signals ({pd.Timestamp(cut).date()} on), held out"
    train_m = ~test
    if train_m.sum() < MIN_ROWS // 2 or test.sum() < 150:
        return {"ok": False, "msg": "Not enough signals to train and test fairly yet."}
    say(f"Training on {int(train_m.sum()):,} signals, testing on {int(test.sum()):,}…")
    cand = Model(_build(A[train_m], y[train_m]))
    pc = cand.proba(A[test])
    a_new = auc(y[test], pc)
    if old and fair:
        a_old = auc(y[test], old.proba(A[test]))
        replaced = a_new > a_old
    else:   # the current model has seen these signals (unfair to compare): its own unseen-test score instead
        a_old = float((old.spec.get("test") or {}).get("auc", float("nan"))) if old else float("nan")
        replaced = a_new >= ACCEPT_AUC and not (a_old == a_old and a_new < a_old - 0.01)
    say("Building the report…")
    final_spec = _build(A, y) if replaced else None
    res = {"ok": True, "replaced": bool(replaced), "auc_new": a_new, "auc_old": a_old, "how": how,
           "n_train": int(train_m.sum()), "n_test": int(test.sum()), "n_all": len(A),
           "quint": _quint(pc, y[test], r[test]), "base": float(y[test].mean())}
    conf = A.loc[test, "confidence"].astype(str).to_numpy() if "confidence" in A else np.array([])
    res["rules"] = {k: (float(y[test][conf == k].mean()), int((conf == k).sum())) for k in ("High", "Med", "Low")
                    if (conf == k).sum()}
    spec = final_spec or (old.spec if old else cand.spec)
    rep = report(res, Model(spec), A[test], pc)
    res["report"] = rep
    if save:
        data, mp, _md = _paths()
        if replaced:
            final_spec.update(trained_at=time.strftime("%Y-%m-%d %H:%M"), trained_through=str(A["_t"].max()),
                              n=len(A), test=dict(auc=a_new, how=how, quint=res["quint"], rules=res["rules"]))
            tmp = mp.with_suffix(".tmp")
            tmp.write_text(json.dumps(final_spec), encoding="utf-8")
            tmp.replace(mp)
        try:
            rd = data / "Reports"
            rd.mkdir(exist_ok=True)
            (rd / f"ML report {time.strftime('%Y-%m-%d %H%M')}.txt").write_text(rep, encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    return res


def _fname(c: str) -> str:
    if "=" in c:
        k, v = c.split("=", 1)
        return {"source": "source: ", "confidence": "rules' confidence ", "regime": "chart regime ",
                "mom_state": "momentum ", "signal_type": ""}.get(k, k + " ") + v
    return FRIENDLY.get(c, c)


def report(res: dict, m: Model, test_df: pd.DataFrame, p_test: np.ndarray) -> str:
    L = []
    pct = lambda v: f"{v * 100:.0f}%"   # noqa: E731
    L.append("EGO STRIKE · ML report (1-hour win odds)")
    L.append(time.strftime("%Y-%m-%d %H:%M"))
    L.append("")
    if res["replaced"]:
        L.append(f"NEW MODEL IN USE. It scored {res['auc_new']:.3f} on {res['how']}"
                 + (f" (the previous one: {res['auc_old']:.3f})." if res['auc_old'] == res['auc_old'] else "."))
    else:
        L.append(f"Kept the current model: the new one scored {res['auc_new']:.3f} on {res['how']}"
                 + (f" vs {res['auc_old']:.3f} for the current one." if res['auc_old'] == res['auc_old'] else
                    f", below the {ACCEPT_AUC} needed to show anything."))
    L.append("(0.50 = a coin flip; 0.55–0.60 is a useful, honest edge for 1-hour market moves.)")
    L.append(f"Signals with a 1-hour result: {res['n_all']:,} (trained on {res['n_train']:,}, tested on "
             f"{res['n_test']:,}).")
    L.append("")
    L.append("On the test signals, sorted by the new model's odds (lowest fifth → highest fifth):")
    for i, q in enumerate(res["quint"]):
        L.append(f"  {['lowest', 'low', 'middle', 'high', 'highest'][i]:8s} model {pct(q['p'])} → actually won "
                 f"{pct(q['win'])}, average {q['avg']:+.2f}%  ({q['n']:,} signals)")
    L.append(f"  all test signals: won {pct(res['base'])}")
    if res.get("rules"):
        L.append("Your rules' confidence on the same signals: " +
                 ", ".join(f"{k} won {pct(v[0])} ({v[1]:,})" for k, v in res["rules"].items()))
    L.append("")
    b = np.array(m.spec["coef"][1:])
    order = np.argsort(b)
    L.append("What raises the odds (strongest first):")
    for i in order[::-1][:8]:
        if b[i] > 0.01:
            L.append(f"  + {_fname(m.cols[i])}")
    L.append("What lowers the odds:")
    for i in order[:8]:
        if b[i] < -0.01:
            L.append(f"  − {_fname(m.cols[i])}")
    L.append("")
    try:                                      # the worst fifth: what sets it apart (suggestions to look at)
        q = pd.Series(p_test).rank(pct=True).to_numpy()
        lo = q <= 0.2
        Z = m.matrix(test_df)
        diff = Z[lo].mean(0) - Z.mean(0)
        L.append("The lowest fifth (the setups to be most careful with) stands out by:")
        for i in np.argsort(-np.abs(diff))[:6]:
            L.append(f"  {'more' if diff[i] > 0 else 'less'}: {_fname(m.cols[i])}")
        st = test_df.get("signal_type")
        if st is not None:
            g = pd.DataFrame({"t": st.astype(str).to_numpy(), "p": p_test,
                              "w": (test_df[TARGET] > 0).astype(float).to_numpy()})
            g = g.groupby("t").agg(n=("w", "size"), model=("p", "mean"), won=("w", "mean"))
            g = g[g.n >= 40].sort_values("model")
            if len(g):
                L.append("")
                L.append("By signal type (40+ test signals): model's average odds vs what happened")
                for t, row in g.iterrows():
                    L.append(f"  {t[:34]:34s} model {pct(row.model)}  actual {pct(row.won)}  ({int(row.n):,})")
    except Exception:  # noqa: BLE001
        log.exception("ml report")
    L.append("")
    L.append("Use: a second opinion next to the rules. Ideas worth testing as rule switches come from the lists "
             "above; nothing here changes a signal by itself.")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ live
def predict_row(row: dict) -> float:
    """Odds (0..1) that this logged signal wins after 1 hour; NaN when the model is off / missing / not a trade."""
    try:
        if not int(row.get("side") or 0):
            return float("nan")
        m = load_model()
        if m is None:
            return float("nan")
        return m.proba_row(row)
    except Exception:  # noqa: BLE001
        return float("nan")


def status() -> str:
    m = load_model()
    if m is None:
        return "No model yet."
    t = m.spec.get("test", {})
    return (f"Trained {m.spec.get('trained_at', '?')} on {m.spec.get('n', 0):,} signals · test score "
            f"{t.get('auc', float('nan')):.3f} on {t.get('how', '?')}")
