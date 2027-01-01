<img src="images/logo.png" alt="EGO STRIKE logo" width="72" align="left">

# EGO STRIKE

<br clear="left">

It started as me just wanting to be able to watch charts and price action while I looked at trades on my phone. It grew into something much bigger.

A real-time trading research platform in Python (pandas, NumPy, scikit-learn, PySide6, SQLite, multiprocessing). It streams stock, options, index, futures and crypto data, scans a watchlist for rule-based setups, scores each one with EGO (a proprietary −100 to +100 conviction score), reads dealer positioning from raw option chains, and logs every signal with ~300 fields of context. That way every rule gets tested against data instead of being trusted.

**Project page:** https://pmadathiparampil.github.io/ego-strike/ · **Feature audit:** [`FEATURE_AUDIT.md`](FEATURE_AUDIT.md)

## Highlights

- **Signals earn the screen.** A signal type is shown only if it holds up in both halves of the data. The record now covers **145,000+ labeled signals over 338 trading days** (backtested history plus a live log), and live signals are checked against the backtester's regenerated signals for the same days.
- **No-lookahead backtesting.** Historical minute data is replayed through the same signal code the live app runs, with modeled costs, in parallel chunks.
- **Champion–challenger modeling.** A ridge logistic regression written from scratch in NumPy (AUC **0.587** on 16,000+ signals it had never seen, a solid edge for one-hour market moves; high-confidence signals called the next hour's direction correctly **62%** of the time across 338 days of history, and 57–62% on live trading days). It now competes with a scikit-learn gradient-boosted-tree challenger on every retrain. The trees take over only by winning in **both halves** of the unseen data. Odds reach the screen only after passing two separate test periods.
- **Dealer positioning from raw chains:** Black-Scholes greeks, an implied-volatility solver, gamma by strike, walls, the zero-gamma flip, vanna and charm, turned into a plain-language read of where price is pulled to and pushed away from.
- **56 automated studies** re-grade every signal type, rule and model as data grows.
- **On my phone, on demand.** A Telegram bot sends important alerts and takes commands, or plain English, to change settings, streams a live view of the screen, and installs new versions sent from my phone. An on-demand Claude API read of the day has per-request cost tracking and a monthly cap. Daily pre-market and close reports are generated automatically.
- **Order flow marked only by the bid and ask.** Each trade counts as a buy or a sell only if it printed at the ask or the bid; everything else is shown as no side, with no guessing.
- **Built for a live market:** a priority lane keeps charts and prices first, trades are processed in time-boxed slices, and the Study, ML and exports run in background processes.

## Code

Selected modules are in [`screener/`](screener/), with a guide to each file in [`screener/README.md`](screener/README.md):

- **Modeling:** ridge logistic regression with a time-based holdout, champion–challenger retraining and the gradient-boosted-tree challenger (`core/ml.py`)
- **Backtesting:** event-driven replay through the live signal code with no lookahead, scored after costs (`core/backtest.py`)
- **Options analytics:** Black-Scholes greeks, dealer gamma exposure and zero-gamma levels (`options/`)
- **Quant and order flow:** pairs z-scores, GARCH(1,1), footprints and cumulative volume delta (`core/`)
- **Bid/ask order flow:** trade marking by the live bid and ask with no guessing, the Flow box, and session restore with a missed-trade fill (`core/trade_sides.py`, `core/flow_box.py`, `core/session_store.py`)
- **Closing imbalance and index changes:** a watcher that parses public feeds for the 3:50 PM imbalance and S&P index additions and deletions (`core/close_watch.py`)
- **Phone and platform:** the Telegram client with a live view (`core/telegram.py`), and the installer with versioned updates and rollback (`appinstall.py`, `updater.py`)
- **Tests:** `pytest` tests for the public modules (`tests/`)

**Kept private:** the EGO scoring rules, signal logic, trading strategies, trained model weights and training data, broker integrations and the desktop UI. The full platform can be walked through in an interview.

This repository also holds the project page (`index.html`), screenshots and the logo (`images/`) and the feature audit (`FEATURE_AUDIT.md`).
