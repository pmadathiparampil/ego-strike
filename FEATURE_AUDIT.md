# EGO STRIKE · Feature audit (v5.8; now on v7)

> Every part of the platform, what it does, what it costs to run, and what the data says about it.
> Signals have to earn their place on screen: nothing here is trusted because it sounds right.

**6 data sources · ~300 fields logged per signal · 145,000+ labeled signals over 338 trading days · 56 automated studies** (updated for v7, Dec 2026)

**Legend**
🟢 **Core**: the platform depends on it · 🔵 **Proven**: passed the Study on held-out data · 🟡 **Info**: useful context, not a trade signal · 🔴 **Retired**: failed repeatedly, removed or off screen

---

## ⚡ The live engine

| Feature | What it does | Window cost | Status |
|---|---|---|---|
| **Real-time feeds** | Alpaca SIP (every US stock trade) and OPRA (options), Charles Schwab (indexes, futures, breadth), Coinbase (BTC), Finnhub (news), FRED (macro), SEC EDGAR (filings) | Own threads | 🟢 |
| **Trade processing** | Every print classified buy or sell, rolled into candles, footprints and session delta in time-boxed ~10 ms slices so the window never waits on a burst | ~8% of window time | 🟢 |
| **Charts** | Live candles, footprint cells and per-candle buy − sell delta, VWAP bands, zones, key levels, channels, gamma levels and dark-pool levels | ~10% (the largest) | 🟢 |
| **Priority lane** | Charts and prices first; alerts, the signal log and reports wait for a free moment (≤ ~10 s). A stall log records anything that still freezes | Negligible | 🟢 |
| **Separate processes** | The Study, the ML retraining, CSV exports and backtest workbooks run outside the window, at low priority | 0% | 🟢 |

**Measured:** in a simulated 75,000-trades-per-second flood, the longest freeze fell from 372–426 ms to under 220 ms, and saving the signal log went from a 2.8 s freeze to 3 ms after moving it to SQLite with changed-rows-only writes.

---

## 🔭 Scanner and signals

| Feature | What it does | Status |
|---|---|---|
| **Scanner** | Ranks the watchlist by setup, stretch, momentum and the EGO conviction score (−100 to +100; the formula is private) | 🟢 |
| **Signal column + ticker day view** | The latest signal shown for each ticker and its age; one click opens the ticker's whole day: every signal and how it did, every level within 1.5%, the gamma read and Biggest Fish events | 🟢 |
| **Winners list** | Only signal types that beat "the other way" in **both halves** of the data reach the screen; everything else is still logged | 🔵 Shown **+14 pts** vs hidden **−2** at 1 hour |
| **Base-rate check** | Each signal is compared with a random entry on the same ticker and day, so a rally can't flatter longs | 🔵 Shown signals beat it by **+11 pts**, longs and shorts |
| **Confidence grades** | High / Medium / Low on every setup | 🔵 High beats Low by **+10.6 pts** at 1 hour |
| **Hold rule (no flip-flops)** | A label changes only after the new one holds 5 minutes; the same ticker can't flip direction within 10 minutes | 🟢 |
| **Live 15-minute read** | "Uptrend looks over", "downtrend starting" while the 15-minute candle is still forming; top and bottom calls are tagged with whether the 15-minute backs them | 🟢 Being measured |
| **Alerts** | Pop-ups for shown signals, Biggest Fish breaks, strong gamma pockets and 15-minute turns; today's list survives a restart | 🟢 |
| BOUNCE ✓ / REJECT ✓, EGO turning, EMA crosses | Shown as ℹ context | 🟡 No edge as entries |
| Day-type gating, focus filter, scalp plans, runner check | Rules that once decided what you saw | 🔴 Failed every Study run |
| Bullish single option prints, "buyer absorbing at the low" | Logged only | 🔴 Lost on consecutive days |

---

## 🧲 Options and dealer positioning

| Feature | What it does | Status |
|---|---|---|
| **Options analytics from raw chains** | Black-Scholes greeks and implied-vol solver (NumPy, no SciPy), dealer gamma by strike, call / put walls, zero-gamma flip, vanna and charm, SPX / NDX index gamma | 🟢 |
| **Pull / Push read** | Plain-language dealer map, rebuilt live: *Pulled to* (long-gamma strikes), *Pushed away* (short-gamma strikes, next stop), live vanna drift when IV falls, the 2–4 PM charm pin, levels whose pull is spent | 🟢 |
| **One strength scale** | Every strike, wall and pocket is strong / medium / weak against the biggest strike within ~2 days' moves, everywhere in the app | 🟢 |
| **Gamma × signals** | Which setups pay for option buyers by regime | 🔵 Shown signals in long gamma: **+26 pts**, ~**+7%** estimated on a 7-day contract |
| **Dealer-map scorecard** | Each morning's map graded after the close: pulls reached, fast-zone breaks and their run, the 2 PM pin | 🟢 Grading |
| Walls as magnets / pins | Tested touch by touch | 🟡 Walls hold ~40%; pins rarely last an hour |

---

## 🌊 Order flow

| Feature | What it does | Status |
|---|---|---|
| **Biggest Fish** | Ladder of levels where size traded or was defended, with an estimate of which way is "easier" | 🟢 |
| Level **breaks** | Pop-up alerts, marked *quick scalp* | 🔵 Real push, but 57% snap back within the hour |
| Direction calls and path flips | Shown as context only | 🟡 Coin flip as calls |
| **Footprint and CVD** | Buy and sell volume at every price of every candle, session cumulative delta, divergences | 🟢 |
| **Dark-pool levels** | Off-exchange blocks grouped into levels, each counted as tested / held / broke from its first print | 🟡 Context |

---

## 🧪 Research and testing

| Feature | What it does | Status |
|---|---|---|
| **No-lookahead backtester** | Replays minute data through the same code the live app runs; parallel chunks; modeled costs; writes its workbook directly (no Excel automation) | 🟢 |
| **The Study** | 22 sections in a background process: winners list, base rate, confidence, gamma regime × setup, level touches by touch number, squeeze-zone grading, exit plans and entry timing replayed on 1-minute candles | 🟢 |
| **Exit replay** | Eight exit plans replayed minute by minute per setup style and gamma regime | 🔵 Hold-60-min beat take-first-target (~+2.3% vs +0.5% est.) |
| **ML second opinion** | Ridge logistic regression from scratch in NumPy, walk-forward tested, champion–challenger, promoted to the screen only after passing two separate test periods | 🟡 Background only: not yet over its bar |
| **Signal log** | SQLite, ~300 fields per signal, results filled in from 1 minute to 5 days; signals older than 60 days archived automatically | 🟢 |

---

## 📊 Reports and context

| Feature | What it does | Status |
|---|---|---|
| **After-close report** | Built in the background when the window is free; dealer-map scorecard, tomorrow's map, the day's signals | 🟢 |
| **Morning report** | Today's dealer map and the overnight picture | 🟢 |
| **Market regime and macro** | Month / week / day regime, VIX term structure, rates and credit; logged with every signal so it can be tested | 🟡 Context |
| **Financials (SEC EDGAR)** | Company filings for longer-term holds | 🟢 |
| **Multi-day page** | Daily-bar scanner for longer holds (off by default; being rebuilt) | 🟡 |

---

## 🛠 Platform

Installable Windows app with versioned self-updates and rollback, demo mode that runs without API keys, offscreen smoke tests, a stall log, and a background-process pool that keeps heavy work away from the charts.

---

### How a feature earns 🔵

1. It's logged on every live and backtested signal.
2. It has to beat the alternative in **both halves** of the data, not just overall.
3. It has to beat **a random entry on the same day and ticker** (the base rate).
4. It's re-tested on every Study run. A feature that stops working drops back to 🟡 or 🔴 automatically.

*Kept private: the EGO formula, signal rules, model weights, training data and broker integrations.*
