"""v7.4: the MOC imbalance and index changes.

MOC imbalance: from 3:49:30 to 3:58 PM ET, checks FinancialJuice (their RSS feed, then their public Telegram
channel page) every 5 seconds for the "MOC Imbalance" post and reads its numbers exactly as published (S&P 500,
Nasdaq 100, Dow 30, Mag 7, in $ millions). A later "MOC Imbalance" post the same afternoon is taken as the update.
Each day goes to moc_imbalance.csv with SPY / QQQ at the post, at the 4:00 close and at the next day's open.

Index changes: every 5 minutes checks S&P Dow Jones Indices' own press releases (the official source: the
"… Set to Join S&P 500" releases with their table of additions / deletions and the effective date), plus
FinancialJuice headlines that mention index changes (Nasdaq-100, Russell, S&P). New ones go to your phone and
to index_changes.json. The scheduled big closes (S&P / Nasdaq quarterly rebalances, the Nasdaq-100 December
reshuffle, the Russell June / December reconstitutions) are worked out from the calendar rules.

Every source is a public page or feed: no keys. Anything that matched or nearly matched is saved word for word
to close_watch_raw.log, so a change in how a source words its posts can be fixed quickly. Nothing is guessed:
a missing post shows as missing.
"""
from __future__ import annotations

import datetime as dt
import html as _html
import json
import logging
import re
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

try:
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001
    ET = dt.timezone(dt.timedelta(hours=-5))

FJ_RSS = ["https://www.financialjuice.com/feed.ashx?xy=rss"]
FJ_TG = ["https://t.me/s/financialjuice", "https://t.me/s/FinancialJuice"]
SPDJI_RSS = ["https://press.spglobal.com/index.php?s=2429&pagetemplate=rss",
             "https://press.spglobal.com/?pagetemplate=rss",
             "https://press.spglobal.com/news-releases?pagetemplate=rss",
             "http://investor.spglobal.com/RSS-Feeds/Index?KeyGenPage=1073751617"]
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EGO-STRIKE/7.4 (personal use)"}

MOC_START = (15, 49, 30)
MOC_END = (15, 58, 0)
KEYS = (("spx", r"S\s*&\s*P\s*500"), ("ndx", r"Nasdaq\s*-?\s*100"), ("dow", r"Dow\s*(?:Jones\s*)?30"),
        ("mag7", r"Mag(?:nificent)?\s*-?\s*7"))
LABEL = {"spx": "S&P", "ndx": "NDX", "dow": "Dow", "mag7": "Mag 7"}
_NUM = r"([+\-−–]?\s*\$?\s*[\d,]+(?:\.\d+)?)\s*(bln|billion|bn|b|mln|million|mn|m)?"


def now_et() -> dt.datetime:
    return dt.datetime.now(ET)


def _text(s: str) -> str:
    s = re.sub(r"<br\s*/?>", "\n", s or "", flags=re.I)
    s = re.sub(r"</(p|div|tr|li)>", "\n", s, flags=re.I)
    s = re.sub(r"</t[dh]>", " | ", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = _html.unescape(s).replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", s)


def parse_moc(text: str) -> dict | None:
    """'MOC Imbalance S&P 500: +4702 mln Nasdaq 100: +1848 mln …' → {"spx": 4702.0, …} in $ millions, or None."""
    t = _text(text)
    if not re.search(r"\bMOC\b.*imbalance|imbalance.*\bMOC\b|market[- ]on[- ]close imbalance", t, re.I | re.S):
        return None
    out = {}
    for k, rx in KEYS:
        m = re.search(rx + r"\s*[:=]?\s*" + _NUM, t, re.I)
        if not m:
            continue
        raw = m.group(1).replace("−", "-").replace("–", "-").replace("$", "").replace(",", "").replace(" ", "")
        try:
            v = float(raw)
        except ValueError:
            continue
        unit = (m.group(2) or "mln").lower()
        if unit in ("bln", "billion", "bn", "b"):
            v *= 1000.0
        out[k] = v
    return out if "spx" in out else None


def fmt_m(v: float) -> str:
    a = abs(v)
    s = "+" if v > 0 else "−" if v < 0 else ""
    return f"{s}${a / 1000:.2f}B" if a >= 1000 else f"{s}${a:,.0f}M"


def moc_line(vals: dict, upd: bool = False) -> str:
    spx = vals.get("spx", 0.0)
    side = "buy" if spx > 0 else "sell" if spx < 0 else "flat"
    parts = [f"S&P {fmt_m(spx)} {side}"] + [f"{LABEL[k]} {fmt_m(vals[k])}" for k in ("ndx", "dow", "mag7")
                                             if k in vals]
    return ("MOC update: " if upd else "MOC 3:50: ") + " · ".join(parts)


# ---------- the calendar of scheduled index closes ----------
def _nth_weekday(y, m, wd, n):
    d = dt.date(y, m, 1)
    d += dt.timedelta(days=(wd - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


def _last_weekday(y, m, wd):
    d = dt.date(y, m + 1, 1) - dt.timedelta(days=1) if m < 12 else dt.date(y, 12, 31)
    return d - dt.timedelta(days=(d.weekday() - wd) % 7)


def scheduled(year: int) -> list[tuple[dt.date, str]]:
    """Closes where index funds trade by rule. Friday = 4."""
    out = []
    for m in (3, 6, 9, 12):
        out.append((_nth_weekday(year, m, 4, 3), "S&P / Nasdaq quarterly rebalance at the close (also options "
                                                 "expiration)" + (" · Nasdaq-100 annual reshuffle" if m == 12 else "")))
    out.append((_last_weekday(year, 6, 4), "Russell reconstitution at the close (June)"))
    out.append((_nth_weekday(year, 12, 4, 2), "Russell reconstitution at the close (December)"))
    return sorted(out)


class CloseWatch:
    def __init__(self, data_dir: Path, send=None, price=None):
        """send(text, kind) → your phone; price(sym) → last price (for the log)."""
        self.dir = Path(data_dir)
        self.send = send or (lambda t, k: None)
        self.price = price or (lambda s: float("nan"))
        self.moc = {}              # {"day", "vals", "t", "src", "upd_vals", "upd_t", "missing"}
        self.idx = self._load_idx()
        self.status = {}           # source → "ok" / error text
        self._seen_fj, self._seen_sp = set(), set()
        self._stop = False
        self._last_idx_poll = 0.0
        self._reminded = set()
        self._lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True, name="close-watch").start()

    # ---------- what the charts show ----------
    def chart_line(self, sym: str | None = None) -> tuple[str, str] | None:
        """(text, color) for the top of the chart, or None. Countdown from 3:40, the numbers from 3:50 to 4:10."""
        n = now_et()
        if n.weekday() >= 5:
            return None
        hm = (n.hour, n.minute, n.second)
        day = n.date().isoformat()
        m = self.moc if self.moc.get("day") == day else {}
        out = None
        if m.get("vals"):
            if hm < (16, 10, 0):
                v = m["upd_vals"] or m["vals"]
                c = "#3fb950" if v.get("spx", 0) > 0 else "#f85149" if v.get("spx", 0) < 0 else "#e8eaed"
                out = (moc_line(v, bool(m.get("upd_vals"))), c)
        elif (15, 40, 0) <= hm < (15, 50, 0):
            left = (dt.datetime.combine(n.date(), dt.time(15, 50), ET) - n).total_seconds()
            out = (f"MOC imbalance in {int(left // 60)}:{int(left % 60):02d}", "#e3b341")
        elif (15, 50, 0) <= hm < MOC_END:
            out = ("MOC imbalance: waiting for the post…", "#e3b341")
        elif MOC_END <= hm < (16, 10, 0):
            out = ("MOC imbalance: not posted (FinancialJuice)", "#9aa4b2")
        if sym:
            eff = self.effective_today(sym)
            if eff:
                t = f"Index close today: {eff}"
                out = (out[0] + "  ·  " + t, out[1]) if out else (t, "#e3b341")
        return out

    def effective_today(self, sym: str) -> str:
        """The index change this ticker trades at today's close ('added to the S&P 500'), or ''."""
        td = now_et().date().isoformat()
        for e in self.idx.get("changes", []):
            if e.get("trade_day") == td and e.get("ticker", "").upper() == str(sym).upper():
                return f"{'added to' if e.get('action') == 'Addition' else 'removed from'} the {e.get('index')}"
        return ""

    # ---------- the loop ----------
    def _run(self):
        time.sleep(20)
        while not self._stop:
            try:
                n = now_et()
                hm = (n.hour, n.minute, n.second)
                if n.weekday() < 5 and MOC_START <= hm < MOC_END:
                    self._moc_tick(n)
                    time.sleep(5)
                    continue
                if n.weekday() < 5 and MOC_END <= hm < (16, 10, 0) and self.moc.get("day") != n.date().isoformat():
                    self._moc_missing(n)
                self._log_after(n)
                if time.time() - self._last_idx_poll > 300:
                    self._last_idx_poll = time.time()
                    self._index_tick(n)
                self._reminders(n)
            except Exception:  # noqa: BLE001
                log.exception("close watch")
            time.sleep(15)

    # ---------- fetching ----------
    def _get(self, url, timeout=8):
        import requests
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            r.raise_for_status()
            self.status[url] = "ok"
            return r.text
        except Exception as e:  # noqa: BLE001
            self.status[url] = f"{type(e).__name__}: {str(e)[:120]}"
            return None

    def _fj_items(self):
        """FinancialJuice posts as (id, time or None, text): RSS first, the public Telegram page if that fails."""
        items = []
        for u in FJ_RSS:
            x = self._get(u)
            if not x:
                continue
            for it in re.findall(r"<item>(.*?)</item>", x, re.S | re.I):
                title = re.search(r"<title>(.*?)</title>", it, re.S | re.I)
                desc = re.search(r"<description>(.*?)</description>", it, re.S | re.I)
                guid = re.search(r"<guid[^>]*>(.*?)</guid>", it, re.S | re.I)
                pub = re.search(r"<pubDate>(.*?)</pubDate>", it, re.S | re.I)
                txt = _html.unescape(re.sub(r"<!\[CDATA\[|\]\]>", "", (title.group(1) if title else "") + "\n"
                                            + (desc.group(1) if desc else "")))
                t = None
                if pub:
                    try:
                        from email.utils import parsedate_to_datetime
                        t = parsedate_to_datetime(pub.group(1).strip()).astimezone(ET)
                    except Exception:  # noqa: BLE001
                        t = None
                items.append(("rss:" + (guid.group(1).strip() if guid else txt[:80]), t, txt))
            if items:
                return items, "FinancialJuice RSS"
        for u in FJ_TG:
            x = self._get(u)
            if not x:
                continue
            for blk in re.split(r'<div class="tgme_widget_message_wrap', x)[1:]:
                mid = re.search(r'data-post="([^"]+)"', blk)
                body = re.search(r'<div class="tgme_widget_message_text[^"]*"[^>]*>(.*?)</div>', blk, re.S)
                tm = re.search(r'<time[^>]*datetime="([^"]+)"', blk)
                if not body:
                    continue
                t = None
                if tm:
                    try:
                        t = dt.datetime.fromisoformat(tm.group(1).replace("Z", "+00:00")).astimezone(ET)
                    except Exception:  # noqa: BLE001
                        t = None
                items.append(("tg:" + (mid.group(1) if mid else body.group(1)[:80]), t, _text(body.group(1))))
            if items:
                return items, "FinancialJuice Telegram"
        return [], None

    def _raw(self, src, text):
        try:
            with open(self.dir / "close_watch_raw.log", "a", encoding="utf-8") as f:
                f.write(f"--- {now_et():%Y-%m-%d %H:%M:%S} ET · {src}\n{text.strip()[:2000]}\n")
        except Exception:  # noqa: BLE001
            pass

    # ---------- MOC ----------
    def _moc_tick(self, n):
        day = n.date().isoformat()
        if self.moc.get("day") != day:
            self.moc = {"day": day, "vals": None, "t": None, "src": None, "upd_vals": None, "upd_t": None}
        items, src = self._fj_items()
        if src is None:
            return
        for iid, t, txt in items:
            if iid in self._seen_fj:
                continue
            if t is not None and (t.date() != n.date() or (t.hour, t.minute) < (15, 44)):
                self._seen_fj.add(iid)
                continue
            low = txt.lower()
            if "imbalance" in low:
                self._raw(src, txt)
            v = parse_moc(txt)
            if not v:
                if "imbalance" not in low:
                    self._seen_fj.add(iid)
                continue
            self._seen_fj.add(iid)
            with self._lock:
                if self.moc["vals"] is None:
                    self.moc.update(vals=v, t=n.strftime("%H:%M:%S"), src=src)
                    self.send(moc_line(v) + f"  ({src})", "moc")
                    self._log_moc(day, v, src, update=False)
                elif v != self.moc["vals"] and v != self.moc.get("upd_vals"):
                    self.moc.update(upd_vals=v, upd_t=n.strftime("%H:%M:%S"))
                    self.send(moc_line(v, True) + f"  ({src})", "moc")
                    self._log_moc(day, v, src, update=True)

    def _moc_missing(self, n):
        day = n.date().isoformat()
        self.moc = {"day": day, "vals": None, "missing": True}
        st = "; ".join(f"{k.split('/')[2]}: {v}" for k, v in self.status.items() if "financialjuice" in k.lower())
        self.send("MOC imbalance: no FinancialJuice post found by 3:58 PM ET" + (f" ({st})" if st else ""), "moc")
        self._log_moc(day, {}, None, update=False)

    def _csv(self):
        return self.dir / "moc_imbalance.csv"

    def _log_moc(self, day, v, src, update):
        try:
            p = self._csv()
            new = not p.exists()
            with open(p, "a", encoding="utf-8") as f:
                if new:
                    f.write("date,time,kind,spx_m,ndx_m,dow_m,mag7_m,source,spy_at_post,qqq_at_post,spy_close,"
                            "qqq_close,spy_next_open,qqq_next_open\n")
                g = lambda k: "" if k not in v else f"{v[k]:.0f}"  # noqa: E731
                px = lambda s: self.price(s)  # noqa: E731
                f.write(f"{day},{now_et():%H:%M:%S},{'update' if update else ('first' if v else 'missing')},"
                        f"{g('spx')},{g('ndx')},{g('dow')},{g('mag7')},{src or ''},"
                        f"{px('SPY'):.2f},{px('QQQ'):.2f},,,,\n")
        except Exception:  # noqa: BLE001
            log.exception("moc log")

    def _log_after(self, n):
        """Fill the close (4:00:30+) and the next open (9:30:30+) into moc_imbalance.csv."""
        try:
            p = self._csv()
            if not p.exists() or n.weekday() >= 5:
                return
            hm = (n.hour, n.minute)
            want = "close" if (16, 0) <= hm < (16, 30) else "open" if (9, 30) <= hm < (10, 0) else None
            if want is None or (want, n.date()) in self._reminded:
                return
            if want == "close" and (n.hour, n.minute, n.second) < (16, 0, 30):
                return
            rows = p.read_text(encoding="utf-8").splitlines()
            if len(rows) < 2:
                return
            changed = False
            for i in range(1, len(rows)):
                c = rows[i].split(",")
                if len(c) < 14:
                    continue
                if want == "close" and c[0] == n.date().isoformat() and not c[10]:
                    c[10], c[11] = f"{self.price('SPY'):.2f}", f"{self.price('QQQ'):.2f}"
                    changed = True
                elif want == "open" and c[0] < n.date().isoformat() and not c[12]:
                    c[12], c[13] = f"{self.price('SPY'):.2f}", f"{self.price('QQQ'):.2f}"
                    changed = True
                rows[i] = ",".join(c)
            if changed:
                p.write_text("\n".join(rows) + "\n", encoding="utf-8")
            self._reminded.add((want, n.date()))
        except Exception:  # noqa: BLE001
            log.exception("moc log close / open")

    # ---------- index changes ----------
    def _load_idx(self):
        try:
            return json.loads((self.dir / "index_changes.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {"changes": [], "headlines": [], "seen": []}

    def _save_idx(self):
        try:
            self.idx["changes"] = self.idx["changes"][-400:]
            self.idx["headlines"] = self.idx["headlines"][-200:]
            self.idx["seen"] = self.idx["seen"][-2000:]
            (self.dir / "index_changes.json").write_text(json.dumps(self.idx, indent=1), encoding="utf-8")
        except Exception:  # noqa: BLE001
            log.exception("index changes save")

    _ROW = re.compile(r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},\s*\d{4}|"
                      r"\d{1,2}-[A-Z][a-z]{2}-\d{2})\s*\|\s*(S&P\s*(?:500|100|MidCap\s*400|SmallCap\s*600))\s*\|\s*"
                      r"((?i:addition|deletion))\s*\|\s*([^|]{2,80}?)\s*\|\s*([A-Z][A-Z.]{0,6})\s*\|")

    _ROW2 = re.compile(r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},\s*\d{4})\s+"
                       r"(S&P\s*(?:500|100|MidCap\s*400|SmallCap\s*600))\s+((?i:addition|deletion))\s+(.{2,60}?)\s+"
                       r"([A-Z]{1,5}(?:\.[A-Z])?)\s+(?=Information|Health|Financials|Industrials|Energy|Materials|"
                       r"Utilities|Real Estate|Consumer|Communication)")

    @staticmethod
    def _date(s):
        s = s.replace("Sept", "Sep").replace(".", "")
        for f in ("%b %d, %Y", "%B %d, %Y", "%d-%b-%y"):
            try:
                return dt.datetime.strptime(s.strip(), f).date()
            except ValueError:
                continue
        return None

    @staticmethod
    def _prev_trading_day(d):
        d -= dt.timedelta(days=1)
        while d.weekday() >= 5:
            d -= dt.timedelta(days=1)
        return d

    def parse_spdji(self, text: str) -> list[dict]:
        """The table rows of an S&P DJI release → [{effective, trade_day, index, action, company, ticker}].
        S&P changes take effect before the open, so funds trade at the close of the trading day before."""
        out = []
        if "&lt;" in (text or ""):                     # HTML escaped inside an RSS description
            text = _html.unescape(text)
        flat = _text(text)
        ms = list(self._ROW.finditer(flat.replace("\n", " | ")))
        if not ms:                                      # plain-text tables (no cell borders)
            ms = list(self._ROW2.finditer(re.sub(r"\s+", " ", flat)))
        for m in ms:
            d = self._date(m.group(1))
            if d is None:
                continue
            out.append({"effective": d.isoformat(), "trade_day": self._prev_trading_day(d).isoformat(),
                        "index": re.sub(r"\s+", " ", m.group(2)), "action": m.group(3).title(),
                        "company": m.group(4).strip(), "ticker": m.group(5).upper()})
        return out

    def _index_tick(self, n):
        seen = set(self.idx.get("seen", []))
        # the first run only learns what's already out there (no burst of old news to your phone)
        self._quiet = not seen
        # 1) S&P Dow Jones Indices press releases (official)
        for u in SPDJI_RSS:
            x = self._get(u, timeout=10)
            if not x:
                continue
            for it in re.findall(r"<item>(.*?)</item>", x, re.S | re.I)[:30]:
                title = _html.unescape(re.sub(r"<!\[CDATA\[|\]\]>", "",
                                              (re.search(r"<title>(.*?)</title>", it, re.S) or [None, ""])[1]))
                link = (re.search(r"<link>(.*?)</link>", it, re.S) or [None, ""])[1].strip()
                if not re.search(r"S&(?:amp;)?P\s*(?:500|100|MidCap|SmallCap)|Dow Jones Industrial", title, re.I):
                    continue
                key = "sp:" + (link or title)
                if key in seen:
                    continue
                seen.add(key)
                self._raw("S&P DJI", title + "\n" + link)
                rows = []
                if link:
                    page = self._get(link + ("&" if "?" in link else "?") + "pagetemplate=rss", timeout=10) \
                        or self._get(link, timeout=10)
                    rows = self.parse_spdji(page or "")
                self._new_changes(title, link, rows, "S&P Dow Jones Indices")
            break
        # 2) FinancialJuice headlines about index changes (Nasdaq-100, Russell, S&P …)
        items, src = self._fj_items()
        for iid, t, txt in items:
            k = "fj:" + iid
            if k in seen:
                continue
            seen.add(k)
            if re.search(r"(join|added to|add(?:ed)? to|remov|replace|delet|drop).{0,40}(S&P\s*500|S&P\s*100|"
                         r"Nasdaq[- ]?100|Russell\s*(?:1000|2000|3000)|Dow Jones Industrial)|"
                         r"(S&P\s*500|Nasdaq[- ]?100|Russell|Dow).{0,30}(rebalanc|reconstitut|addition|deletion)",
                         txt, re.I):
                head = txt.strip().split("\n")[0][:300]
                self._raw(src or "FinancialJuice", txt)
                self.idx["headlines"].append({"time": n.strftime("%Y-%m-%d %H:%M"), "text": head, "src": src})
                if not self._quiet:
                    self.send(f"Index news: {head}  ({src})", "index")
        self.idx["seen"] = list(seen)
        self._save_idx()

    def _new_changes(self, title, link, rows, src):
        have = {(c["ticker"], c["index"], c["effective"], c["action"]) for c in self.idx["changes"]}
        new = [r for r in rows if (r["ticker"], r["index"], r["effective"], r["action"]) not in have]
        for r in new:
            r["src"], r["title"] = src, title
            self.idx["changes"].append(r)
        big = [r for r in new if r["index"] in ("S&P 500", "S&P 100")] or new
        if getattr(self, "_quiet", False):
            return
        if big:
            lines = [f"{'+' if r['action'] == 'Addition' else '−'} {r['ticker']} ({r['company']}) "
                     f"{'to' if r['action'] == 'Addition' else 'out of'} the {r['index']}" for r in big[:12]]
            td = big[0]["trade_day"]
            self.send(f"Index change ({src}): {title}\n" + "\n".join(lines)
                      + f"\nFunds trade at the close on {td} (effective before the open {big[0]['effective']})",
                      "index")
        elif title:
            self.send(f"Index change ({src}): {title}\n{link}", "index")

    # ---------- reminders on the day ----------
    def _reminders(self, n):
        if n.weekday() >= 5:
            return
        td = n.date()
        hm = (n.hour, n.minute)
        for slot, when in (("am", (9, 0)), ("pm", (15, 45))):
            if not (when <= hm < (when[0], when[1] + 10)) or (slot, td) in self._reminded:
                continue
            self._reminded.add((slot, td))
            msgs = [lab for d, lab in scheduled(td.year) if d == td]
            today = [c for c in self.idx.get("changes", []) if c.get("trade_day") == td.isoformat()
                     and c.get("index") in ("S&P 500", "S&P 100")]
            if today:
                msgs.append("Funds trade at the close today: " + ", ".join(
                    f"{'+' if c['action'] == 'Addition' else '−'}{c['ticker']} ({c['index']})" for c in today[:15]))
            if msgs:
                self.send(("Index close today" if slot == "am" else "Index close in 15 min") + ": "
                          + " · ".join(msgs), "index")

    def upcoming(self, days=40) -> list[str]:
        """For the Settings / help: the scheduled closes and announced changes in the next N days."""
        td = now_et().date()
        out = [f"{d:%a %b %d}: {lab}" for y in (td.year, td.year + 1) for d, lab in scheduled(y)
               if td <= d <= td + dt.timedelta(days=days)]
        for c in self.idx.get("changes", []):
            try:
                d = dt.date.fromisoformat(c["trade_day"])
            except Exception:  # noqa: BLE001
                continue
            if td <= d <= td + dt.timedelta(days=days) and c.get("index") in ("S&P 500", "S&P 100"):
                out.append(f"{d:%a %b %d}: {c['action']} {c['ticker']} ({c['index']}) at the close")
        return sorted(set(out))
