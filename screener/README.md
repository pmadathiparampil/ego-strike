# EGO STRIKE: code samples

These are selected modules from EGO STRIKE, a Python trading-research platform. They cover the modeling, backtesting and analytics layers. The EGO scoring rules, signal logic, trained model weights and broker integrations are kept private. The full platform can be walked through in an interview.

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

## Data layer: `data/`

- `base.py`: a provider interface, so data sources (Alpaca, Schwab, Coinbase) can be swapped without touching the analysis code
- `demo_provider.py`: generated data so the app opens and runs without any API keys

## Not included

- EGO score and signal rules
- Trained model weights and training data
- Broker and data-feed integrations, configuration and API keys
- Desktop UI (PySide6), installer and auto-updater
