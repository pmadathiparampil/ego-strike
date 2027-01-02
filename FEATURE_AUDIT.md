# EGO STRIKE · Feature audit (v7)

> Every part of the platform, what it does, what it costs to run, and what the data says about it.
> Signals have to earn their place on screen: nothing here is trusted because it sounds right.

**6 data sources · ~300 fields logged per signal · 145,000+ labeled signals over 338 trading days · 56 automated studies** (updated for v7, Dec 2026)

**Legend**
🟢 **Core**: the platform depends on it · 🔵 **Proven**: passed the Study on held-out data · 🟡 **Info**: useful context, logged and re-tested

---

## ⚡ The live engine

| Feature | What it does | Window cost | Status |
|---|---|---|---|
| **Real-time feeds** | Alpaca SIP (every US stock trade) and OPRA (options), Charles Schwab (indexes, futures, breadth), Coinbase (BTC), Finnhub (news), FRED (macro), SEC EDGAR (filings) | Own threads | 🟢 |
| **Trade processing** | Every print marked against the live bid and ask (at or above the ask = buy, at or below the bid = sell, in between or dark = no side), rolled into candles, footprints and session delta in time-boxed ~10 ms slices so the window never waits on a burst | ~8% of window time | 🟢 |
| **Live option trades** | Option trades for the focused ticker and the main index products stream in within about a second over OPRA; other tickers are polled, and polling takes over automatically if the stream goes quiet | Own thread | 🟢 |
| **Charts** | Live candles, footprint cells and per-candle buy − sell delta, VWAP bands, zones, key levels, channels, gamma levels and dark-pool levels; each chart keeps its own settings, with one "All charts" switch to change every chart at once | ~10% (the largest) | 🟢 |
| **Drawing tools** | Horizontal lines, trend lines and resizable boxes, saved per ticker and shown on every chart of that ticker | Negligible | 🟢 |
| **Clean labels** | Chart labels are placed so they never overlap each other or cover the live candle and price | Negligible | 🟢 |
| **Freeze and crash guards** | Closing and update restarts hand the signal-log export to a separate process, repeated time-zone conversions are cached, chart items are removed safely from under the mouse, and the stall log names the busy thread | Negligible | 🟢 |
| **Priority lane** | Charts and prices first; alerts, the signal log and reports wait for a free moment (≤ ~10 s). A stall log records anything that still freezes | Negligible | 🟢 |
| **Separate processes** | The Study, the ML retraining, CSV exports and backtest workbooks run outside the window, at low priority | 0% | 🟢 |
| **Session restore** | A restart (including after an update) restores the day's order flow and fills in the trades missed while closed | Negligible | 🟢 |

**Measured:** in a simulated 75,000-trades-per-second flood, the longest freeze fell from 372–426 ms to under 220 ms, and saving the signal log went from a 2.8 s freeze to 3 ms after moving it to SQLite with changed-rows-only writes.

---

## 🔭 Scanner and signals

| Feature | What it does | Status |
|---|---|---|
| **Scanner** | Ranks the watchlist by setup, stretch, momentum and the EGO conviction score (−100 to +100; the formula is private) | 🟢 |
| **EGO ≥ 50, high confidence** | The strongest EGO readings on high-confidence setups | 🔵 Profitable in all three market regimes in backtests after costs: **+0.69R** rally, **+0.24R** flat, **+0.27R** decline |
| **Signal column + ticker day view** | The latest signal shown for each ticker and its age; one click opens the ticker's whole day: every signal and how it did, every level within 1.5%, the gamma read and Current events | 🟢 |
| **Winners list** | Only signal types that beat "the other way" in **both halves** of the data reach the screen; everything else is still logged | 🔵 Shown **+14 pts** vs hidden **−2** at 1 hour |
| **Base-rate check** | Each signal is compared with a random entry on the same ticker and day, so a rally can't flatter longs | 🔵 Shown signals beat it by **+11 pts**, longs and shorts |
| **Confidence grades** | High / Medium / Low on every setup | 🔵 High beats Low by **+10.6 pts** at 1 hour |
| **1:1 re-check** | Every signal type is re-graded weekly on a symmetric test: a target and a stop of the same size, first touch within the hour, re-fires counted once, and regular hours only for stocks. Types that hold up in both halves come back on trial | 🔵 Re-checked weekly |
| **Scanner column re-test** | Before low-value scanner columns are hidden, and weekly, each is re-tested against the 1:1 result in both halves, rebuilt from candles with no lookahead | 🟢 |
| **S&P / Nasdaq row** | One scanner row for the S&P 500 and the Nasdaq-100; one click opens their charts | 🟢 |
| **Hold rule (no flip-flops)** | A label changes only after the new one holds 5 minutes; the same ticker can't flip direction within 10 minutes | 🟢 |
| **Live 15-minute read** | "Uptrend looks over", "downtrend starting" while the 15-minute candle is still forming; top and bottom calls are tagged with whether the 15-minute backs them | 🟢 Being measured |
| **Alerts** | Pop-ups for shown signals, Current level breaks, strong gamma pockets and 15-minute turns; today's list survives a restart | 🟢 |
| BOUNCE ✓ / REJECT ✓, EGO turning, EMA crosses | Shown as ℹ context | 🟡 Context |

---

## 📏 Levels

| Feature | What it does | Status |
|---|---|---|
| **Level list** | Prior day, overnight, prior week, opening range, VWAP ±2σ and gamma levels, with a summary-first report of how price behaved at each | 🟢 |
| **Random-line test** | Every level type is compared with randomly placed lines over 647 days of SPY and QQQ, so a level stays on the list only if it beats chance | 🔵 Prior-week high proven as a real stall level (**z ≈ −5** vs random lines) |

---

## 🧲 Options and dealer positioning

| Feature | What it does | Status |
|---|---|---|
| **Options analytics from raw chains** | Black-Scholes greeks and implied-vol solver (NumPy, no SciPy), dealer gamma by strike, call / put walls, zero-gamma flip, vanna and charm, SPX / NDX index gamma | 🟢 |
| **Pull / Push read** | Plain-language dealer map, rebuilt live: *Pulled to* (long-gamma strikes), *Pushed away* (short-gamma strikes, next stop), live vanna drift when IV falls, the 2–4 PM charm pin, levels whose pull is spent | 🟢 |
| **Options flow and gamma additions (added Jan 2027)** | Option trades marked bought / sold, assumed vs seen gamma, a combined S&P / Nasdaq map, a gamma breakdown by product, strength shading, squeeze stages, sweep and burst alerts, pin / grind zones | 🟡 Logged, being tested |
| **One strength scale** | Every strike, wall and pocket is strong / medium / weak against the biggest strike within ~2 days' moves, everywhere in the app | 🟢 |
| **Gamma × signals** | Which setups pay for option buyers by regime | 🔵 Shown signals in long gamma: **+26 pts**, ~**+7%** estimated on a 7-day contract |
| **Dealer-map scorecard** | Each morning's map graded after the close: pulls reached, fast-zone breaks and their run, the 2 PM pin | 🟢 Grading |

---

## 🌊 Order flow

| Feature | What it does | Status |
|---|---|---|
| **Current** | Ladder of levels where size traded or was defended, with an estimate of which way is "easier" | 🟢 |
| Level **breaks** | Pop-up alerts, marked *quick scalp* | 🔵 Real push through the level |
| **Flow box** | On every chart: buying at the ask vs selling at the bid since 9:30, how much of the volume could be marked, $1M+ prints and dark-pool volume, and a live delta line | 🟢 |
| **Footprint and CVD** | Buy and sell volume at every price of every candle, session cumulative delta, divergences | 🟢 |
| **Dark-pool levels** | Off-exchange blocks grouped into levels, each counted as tested / held / broke from its first print | 🟡 Context |

---

## 🧪 Research and testing

| Feature | What it does | Status |
|---|---|---|
| **No-lookahead backtester** | Replays minute data through the same code the live app runs; parallel chunks; modeled costs; writes its workbook directly (no Excel automation) | 🟢 |
| **The Study** | 22 sections in a background process: winners list, base rate, confidence, gamma regime × setup, level touches by touch number, squeeze-zone grading, exit plans and entry timing replayed on 1-minute candles | 🟢 |
| **Exit replay** | Eight exit plans replayed minute by minute per setup style and gamma regime | 🔵 Hold-60-min beat take-first-target (~+2.3% vs +0.5% est.) |
| **Win-probability model** | Ridge logistic regression from scratch in NumPy, walk-forward tested, with a scikit-learn gradient-boosted-tree challenger on every retrain | 🔵 AUC **0.587** on 16,000+ unseen signals; high-confidence calls right **62%** over 338 days, **57–62%** on live days |
| **Bitcoin signals** | 26,000+ Bitcoin signals over 14 months on the 1:1 test, with targets scaled to Bitcoin's daily range | 🔵 Two types passed both halves and are on trial |
| **New weekly studies** | A gamma level study and a study of the readings logged with every signal (both added Jan 2027) | 🟡 Collecting |
| **Signal log** | SQLite, ~300 fields per signal, results filled in from 1 minute to 5 days; signals older than 60 days archived automatically | 🟢 |

---

## 📊 Reports and context

| Feature | What it does | Status |
|---|---|---|
| **After-close report** | Built in the background when the window is free; dealer-map scorecard, tomorrow's map, the day's signals | 🟢 |
| **Morning report** | Today's dealer map and the overnight picture | 🟢 |
| **Closing imbalance** | A countdown at the top of the chart from 3:40 PM ET, then the market-on-close imbalance numbers as soon as they're published, with a phone alert and a daily log | 🟢 |
| **Index changes** | S&P index additions and deletions as they're announced, with reminders on the day they take effect | 🟢 |
| **Market regime and macro** | Month / week / day regime, VIX term structure, rates and credit; logged with every signal so it can be tested | 🟡 Context |
| **Oil and gold** | WTI crude and gold futures as tickers, with contract rolls handled automatically | 🟢 |
| **Short squeeze watch** | Short-interest context on the Financials card | 🟡 Context |
| **Financials (SEC EDGAR)** | Company filings for longer-term holds | 🟢 |

---

## 📱 On my phone

| Feature | What it does | Status |
|---|---|---|
| **Telegram alerts** | Important alerts and the daily reports sent to my phone | 🟢 |
| **Phone commands** | Change settings, switch charts and get chart screenshots by command or plain English | 🟢 |
| **Live view** | Streams the screen to my phone about once a second, and stops by itself when I'm back at the PC | 🟢 |
| **Updates and restarts** | Send a new version from my phone, confirm, and the app installs it and restarts | 🟢 |
| **Claude on demand** | A read of the day from the Claude API only when I ask, with per-request cost tracking and a monthly cap | 🟢 |

---

## 🛠 Platform

Installable Windows app with versioned self-updates and rollback, a shareable edition with a first-start setup guide for new users' own keys, demo mode that runs without API keys, offscreen smoke tests, a stall log, and a background-process pool that keeps heavy work away from the charts.

---

### How a feature earns 🔵

1. It's logged on every live and backtested signal.
2. It has to beat the alternative in **both halves** of the data, not just overall.
3. It has to beat **a random entry on the same day and ticker** (the base rate).
4. It's re-tested on every Study run, so the ratings keep up with new data.

*Kept private: the EGO formula, signal rules, trading strategies, model weights, training data and broker integrations.*
