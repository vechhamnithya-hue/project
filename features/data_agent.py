import logging
import os
from datetime import datetime

import pandas as pd
import yfinance as yf
from alpha_vantage.timeseries import TimeSeries

from core.database import insert_market_data
from features.feature_pipeline import prepare_market_environment

logger = logging.getLogger(__name__)


def fetch_alpha_vantage(symbol, interval="15min"):
    api_key = os.getenv("ALPHAVANTAGE_API_KEY") or os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key or api_key.lower() == "demo":
        logger.warning("No valid Alpha Vantage API key found for %s fallback.", symbol)
        return []

    ts = TimeSeries(key=api_key, output_format="pandas")
    try:
        data, _ = ts.get_intraday(symbol=symbol, interval=interval, outputsize="compact")
        rows = []
        for dt, row in data.iterrows():
            dt_obj = pd.Timestamp(dt, tz="UTC").to_pydatetime() if hasattr(dt, "tzinfo") else datetime.strptime(str(dt), "%Y-%m-%d %H:%M:%S")
            rows.append(
                (
                    dt_obj,
                    symbol,
                    float(row["1. open"]),
                    float(row["2. high"]),
                    float(row["3. low"]),
                    float(row["4. close"]),
                    int(row["5. volume"]),
                )
            )
        return rows
    except Exception as exc:
        logger.warning("Alpha Vantage fallback failed for %s: %s", symbol, exc)
        return []


def fetch_and_store(symbol, period="60d", interval="1h"):
    prepare_market_environment()
    rows = []
    try:
        df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=False, threads=False)
        if df.empty:
            raise ValueError("Empty dataframe from yfinance")

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        for timestamp, row in df.iterrows():
            ts = pd.Timestamp(timestamp)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            rows.append(
                (
                    ts.to_pydatetime(),
                    symbol,
                    float(row["Open"]),
                    float(row["High"]),
                    float(row["Low"]),
                    float(row["Close"]),
                    float(row["Volume"]),
                )
            )
    except Exception as exc:
        logger.warning("yfinance failed for %s: %s. Trying Alpha Vantage fallback...", symbol, exc)
        rows = fetch_alpha_vantage(symbol, interval="15min")

    if rows:
        insert_market_data(rows)
        logger.info("Inserted %s rows for %s", len(rows), symbol)
