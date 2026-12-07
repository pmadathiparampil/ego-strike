"""Data provider interface. Swap providers (Alpaca, Schwab, Polygon...) by
writing a new class with these three methods."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

# on_trade(symbol, utc_timestamp, price, size)
TradeCallback = Callable[[str, pd.Timestamp, float, float], None]
StatusCallback = Callable[[str], None]


def is_crypto(symbol: str) -> bool:
    return "/" in symbol


def news_symbol(symbol: str) -> str:
    """Alpaca news tags crypto without the slash (BTC/USD -> BTCUSD)."""
    return symbol.replace("/", "")


@dataclass
class NewsItem:
    id: int
    time: pd.Timestamp          # UTC
    headline: str
    symbols: list = field(default_factory=list)   # watchlist-style symbols (BTC/USD)
    source: str = ""
    url: str = ""
    summary: str = ""


NewsCallback = Callable[[NewsItem], None]


class Provider:
    name = "base"

    def get_history(self, symbol: str, tf: str) -> pd.DataFrame:
        """Return OHLCV candles for a NATIVE timeframe (see timeframes.NATIVE)."""
        raise NotImplementedError

    def start_stream(self, symbols: list[str], on_trade: TradeCallback, on_status: StatusCallback) -> None:
        """Start pushing live trades. Must not block (run in background threads)."""
        raise NotImplementedError

    def add_symbols(self, symbols: list[str]) -> None:
        """Subscribe more symbols while streaming (called from a worker thread)."""
        raise NotImplementedError

    def get_news(self, symbols: list[str], hours: int = 24) -> list[NewsItem]:
        """Recent headlines for these symbols (newest first). Optional."""
        return []

    def start_news(self, on_news: NewsCallback, on_status: StatusCallback) -> None:
        """Push live headlines (all symbols; the app filters). Optional."""

    def stop(self) -> None:
        pass
