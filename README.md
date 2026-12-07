# EGO STRIKE

A real-time trading research platform (~41,000 lines of Python: pandas, NumPy, PySide6, pyqtgraph, multiprocessing). It streams stock, options, index, futures and crypto data, scans a watchlist for rule-based setups, scores each with EGO (a −100 to +100 conviction score), and logs every signal with ~190 fields of context so each rule can be tested against data instead of trusted.

**Project page:** https://pmadathiparampil.github.io/ego-strike/

## Highlights

- **No-lookahead backtesting:** replays historical minute data through the same signal code the live app runs, with modeled trading costs
- **Robustness rule:** a strategy change is kept only if it improves results in a rally, a flat market and a decline
- **What the data showed:** across ~15,500 live and backtested signals, alignment with the day's trend explained more than any single signal (74% vs 29% directional accuracy at 1 hour)
- **Win-probability model:** ridge logistic regression in NumPy, validated on a time-based holdout with champion–challenger retraining (holdout AUC 0.56; top vs bottom quintile 56% vs 44%)
- **Options analytics from raw chains:** Black-Scholes greeks, implied-vol solver, dealer gamma exposure, zero-gamma level

## Code

Selected modules are in [`screener/`](screener/), with a guide to each file in [`screener/README.md`](screener/README.md):

- **Modeling:** ridge logistic regression with time-based holdout validation and champion–challenger retraining (`core/ml.py`)
- **Backtesting:** event-driven replay through the live signal code with no lookahead, scored after slippage (`core/backtest.py`)
- **Options analytics:** Black-Scholes greeks, dealer gamma exposure and zero-gamma levels (`options/`)
- **Quant and order flow:** pairs z-scores, GARCH(1,1), footprints and cumulative volume delta (`core/`)

**Kept private:** the EGO scoring rules, signal logic, trained model weights and training data, broker integrations and the desktop UI. The full platform can be walked through in an interview.

This repository also holds the project page (`index.html`) and screenshots (`images/`).
