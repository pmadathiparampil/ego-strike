# EGO STRIKE: code samples

These are selected modules from EGO STRIKE, a Python trading-research platform. They cover the modeling, backtesting, analytics, order-flow and platform layers. The EGO scoring rules, signal logic, trained model weights and broker integrations are kept private. The full platform can be walked through in an interview.

Because the signal modules are private, these files are published to be read, not run end to end. `data/demo_provider.py` shows how the app runs without API keys.

## Modeling: `core/ml.py`

A model of the probability that a signal pays within an hour: it reaches a fair target its way before going two targets against.

- **Ridge logistic regression written from scratch in NumPy**, fitted with Newton's method
- **Time-based holdout:** trains on earlier signals, tests on later ones, so the score reflects unseen data rather than a random split that leaks the future
- **Champion–challenger retraining:** a retrained model replaces the current one only if it beats it on the holdout; a first model must beat a coin flip (AUC > 0.52)
- **Leakage check:** an earlier version found a feature that encoded the logging version rather than the market, and it was removed
- Reports AUC and top-vs-bottom quintile win rates on unseen signals
- **Gradient-boosted-tree challenger (scikit-learn):** every retrain also fits a tree model on the same signals. It takes over only if it beats the logistic model by 0.01 AUC in **both halves** of the unseen signals, so a lucky retrain can't sneak in. If scikit-learn is ever missing, the app falls back to the logistic model saved alongside

## Backtesting: `core/backtest.py`

- **Event-driven replay with no lookahead:** past minute candles are fed through the **same scanner and signal code the app runs live**, one step at a time, so the backtest can't see data the live app wouldn't have had
- Caches downloaded history and splits long runs into chunks run in parallel
- Labels every signal with outcomes from 1 minute to 5 days and scores them **after slippage**
- Summarizes results by signal type and time of day, against a base rate

## Options analytics: `options/`

- `bs.py`: Black-Scholes greeks, vectorized in NumPy (no SciPy)
- `model.py`: dealer gamma exposure by strike, the zero-gamma level, and call and put walls, computed from a raw option chain

## Quant and order flow: `core/`

- `quant.py`: pairs-trading z-scores and a GARCH(1,1) volatility forecast
- `footprint.py`: buy and sell volume at each price level of each one-minute candle
- `cvd.py`: session cumulative volume delta
- `scorecard.py`: re-tests each signal type against recorded results as new data arrives
- `indicators.py`, `timeframes.py`, `market_calendar.py`: indicator math, market-hours handling and the NYSE holiday and early-close calendar

## Order flow, marked by the bid and ask: `core/`

- `trade_sides.py`: marks each trade as a buy only at or above the ask and a sell only at or below the bid, against a fresh quote. Prints in between, trades without a fresh quote and dark-pool prints get no side. No tick rule, no guessing. Vectorized, so a burst of thousands of trades is marked in one pass
- `flow_box.py`: the Flow box on every chart: buying at the ask vs selling at the bid since the open and over the last 30 and 5 minutes, how much of the volume could be marked, $1M+ prints, dark-pool volume and the running delta. Windows too thin to mean anything are shown as thin rather than as a percentage
- `session_store.py`: saves the live order-flow state and restores it after a restart, then fills in the trades missed while the app was closed. Older and newer data layouts are read side by side

## Closing imbalance and index changes: `core/close_watch.py`

A background thread that watches public feeds only (no keys): the market-on-close imbalance published at 3:50 PM ET, and S&P index additions and deletions from S&P Dow Jones Indices press releases. It parses the headlines and the release tables, skips anything already seen, logs each day's numbers and fills in the closing price afterwards, and drives the countdown and the line at the top of the chart.

## Phone: `core/telegram.py`

The Telegram client: a sender thread and a long-polling receiver thread, so the app never waits on the network. It respects Telegram's rate limits, queues files sent from the phone (such as an update) for the app to confirm, and streams a live view of the screen by editing one photo message about once a second. The bot token comes only from the local .env.

## Installer and updates: `appinstall.py`, `updater.py`, `paths.py`, `version.py`

- Installs the app per user with versioned folders, a Start-menu shortcut and an uninstall entry
- Checks an update zip before installing it, keeps the previous version for rollback, and restarts into the new one
- Keeps everything personal (keys, settings, history, logs) in one data folder that updates never touch, and never copies keys into backups

## Tests: `tests/`

`pytest` tests for the public modules: bid/ask marking, the Flow box, the missed-trade fill, the imbalance and index-change parsers, and Black-Scholes pricing, greeks and implied volatility.

## Data layer: `data/`

- `base.py`: a provider interface, so data sources (Alpaca, Schwab, Coinbase) can be swapped without touching the analysis code
- `demo_provider.py`: generated data so the app opens and runs without any API keys

## Not included

- EGO score and signal rules
- Trained model weights and training data
- Broker and data-feed integrations, configuration and API keys
- Desktop UI (PySide6)
- Trading strategies
