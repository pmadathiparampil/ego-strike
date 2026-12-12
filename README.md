# EGO STRIKE

A real-time trading research platform (~53,000 lines of Python across ~145 modules: pandas, NumPy, PySide6, pyqtgraph, SQLite, multiprocessing). It streams stock, options, index, futures and crypto data, scans a watchlist for rule-based setups, scores each with EGO (a −100 to +100 conviction score), reads dealer positioning from raw option chains, and logs every signal with ~300 fields of context, so each rule is tested against data instead of trusted.

**Project page:** https://pmadathiparampil.github.io/ego-strike/ · **Full feature audit:** [`FEATURE_AUDIT.md`](FEATURE_AUDIT.md)

## Highlights

- **Signals earn the screen:** a signal type is shown only if it beats the opposite outcome in both halves of the data. Across 17,600+ regular-hours stock signals (55 trading days of live and backtested data), shown signals beat "the other way" by +14 points at 1 hour while hidden ones came out at −2, and on live days they beat a random entry on the same ticker and day by +11 points.
- **No-lookahead backtesting:** replays historical minute data through the same signal code the live app runs, with modeled costs, in parallel chunks.
- **Dealer positioning from raw chains:** Black-Scholes greeks, implied-vol solver, gamma by strike, walls, zero-gamma flip, vanna and charm, turned into a live plain-language read of where price is pulled to and pushed away from.
- **Exits tested, not assumed:** eight exit plans replayed on 1-minute candles per setup style and gamma regime; for shown signals, holding up to an hour beat taking the first target.
- **Honest modeling:** a ridge logistic regression written from scratch in NumPy, walk-forward tested with champion–challenger retraining. It stays off screen until it passes two separate test periods, and it hasn't yet: the platform says so instead of showing its odds.
- **Built for a live market:** a priority lane keeps charts and prices first, trades are processed in time-boxed slices, and the Study, ML and exports run in background processes. Under a simulated 75,000-trades-per-second flood the longest freeze fell from ~400 ms to under 220 ms; the signal log save went from 2.8 s to 3 ms.

## Code

Selected modules are in [`screener/`](screener/), with a guide to each file in [`screener/README.md`](screener/README.md):

- **Modeling:** ridge logistic regression with time-based holdout validation and champion–challenger retraining (`core/ml.py`)
- **Backtesting:** event-driven replay through the live signal code with no lookahead, scored after slippage (`core/backtest.py`)
- **Options analytics:** Black-Scholes greeks, dealer gamma exposure and zero-gamma levels (`options/`)
- **Quant and order flow:** pairs z-scores, GARCH(1,1), footprints and cumulative volume delta (`core/`)

**Kept private:** the EGO scoring rules, signal logic, trained model weights and training data, broker integrations and the desktop UI. The full platform can be walked through in an interview.

This repository also holds the project page (`index.html`), screenshots (`images/`) and the feature audit (`FEATURE_AUDIT.md`).
