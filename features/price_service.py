import logging
from datetime import timedelta

import pandas as pd
import yfinance as yf

from core.database import fetch_market_data
from features.feature_pipeline import prepare_market_environment

logger = logging.getLogger(__name__)


def get_current_price(symbol: str) -> float | None:
    try:
        cached = fetch_market_data(symbol, limit=10)
        if not cached.empty:
            return float(cached["Close"].iloc[-1])

        prepare_market_environment()
        history = yf.Ticker(symbol).history(period="5d", interval="1h")
        if history.empty:
            return None
        return float(history["Close"].iloc[-1])
    except Exception as exc:
        logger.error("Error fetching current price for %s: %s", symbol, exc)
        return None


def get_price_at_or_after(symbol: str, target_time) -> float | None:
    try:
        cached = fetch_market_data(symbol, limit=5000)
        if not cached.empty:
            index = pd.DatetimeIndex(cached.index)
            if index.tz is None:
                index = index.tz_localize("UTC")
            else:
                index = index.tz_convert("UTC")
            target = pd.Timestamp(target_time)
            if target.tzinfo is None:
                target = target.tz_localize("UTC")
            else:
                target = target.tz_convert("UTC")
            mask = index >= target
            if mask.any():
                return float(cached.loc[mask, "Close"].iloc[0])

        prepare_market_environment()
        start = pd.Timestamp(target_time) - timedelta(days=2)
        end = pd.Timestamp(target_time) + timedelta(days=2)
        history = yf.download(
            symbol,
            start=start.to_pydatetime(),
            end=end.to_pydatetime(),
            interval="1h",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        if history.empty:
            return None
        if isinstance(history.columns, pd.MultiIndex):
            history.columns = history.columns.get_level_values(0)
        history.index = pd.to_datetime(history.index, utc=True)
        
        target_ts = pd.Timestamp(target_time)
        if target_ts.tz is None:
            target_ts = target_ts.tz_localize("UTC")
        else:
            target_ts = target_ts.tz_convert("UTC")
            
        future_rows = history[history.index >= target_ts]
        if future_rows.empty:
            return None
        return float(future_rows["Close"].iloc[0])
    except Exception as exc:
        logger.error("Error fetching price at target for %s: %s", symbol, exc)
        return None
