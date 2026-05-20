import logging
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from ta.trend import ADXIndicator

from core.database import engine, init_db

logger = logging.getLogger(__name__)

LABEL_HORIZON_STEPS = 4
ATR_THRESHOLD_MULTIPLIER = 0.6
MIN_THRESHOLD_FLOOR = 0.003

PRICE_QUERY = """
SELECT
    symbol,
    timestamp AT TIME ZONE 'UTC' AS timestamp,
    time_rounded AT TIME ZONE 'UTC' AS time_rounded,
    open,
    high,
    low,
    close,
    volume
FROM stock_prices
WHERE symbol = ANY(%(symbols)s)
ORDER BY symbol, timestamp
"""

TECHNICAL_QUERY = """
SELECT
    symbol,
    timestamp AT TIME ZONE 'UTC' AS timestamp,
    time_rounded AT TIME ZONE 'UTC' AS time_rounded,
    rsi,
    macd,
    macd_signal,
    bb_upper,
    bb_lower,
    bb_width,
    sma_20,
    sma_50,
    ema_20,
    ema_50,
    obv,
    atr,
    volume_ratio,
    return_1d,
    return_3d,
    rsi_slope
FROM technical_indicators
WHERE symbol = ANY(%(symbols)s)
ORDER BY symbol, timestamp
"""

SENTIMENT_QUERY = """
SELECT
    symbol,
    COALESCE(timestamp_rounded, published_at, timestamp) AT TIME ZONE 'UTC' AS time_rounded,
    AVG(COALESCE(sentiment_score, score, 0.0)) AS sentiment_compound,
    SUM(COALESCE(article_count, 1)) AS sentiment_count,
    AVG(COALESCE(relevance_score, 0.0)) AS relevance_score,
    MAX(COALESCE(published_at, timestamp)) AT TIME ZONE 'UTC' AS latest_published_at
FROM news_sentiment
WHERE symbol = ANY(%(symbols)s)
GROUP BY symbol, COALESCE(timestamp_rounded, published_at, timestamp)
ORDER BY symbol, time_rounded
"""

FEATURE_COLUMNS = [
    "symbol_code",
    "rsi",
    "macd",
    "macd_signal",
    "macd_histogram",
    "bb_width",
    "bb_position",
    "bb_squeeze",
    "sma_20_gap",
    "sma_50_gap",
    "ema_20_gap",
    "ema_50_gap",
    "obv_z",
    "volume_ratio",
    "volume_spike",
    "atr_ratio",
    "atr_zscore",
    "trend_strength",
    "adx",
    "return_1d",
    "return_3d",
    "rsi_slope",
    "volatility_24h",
    "momentum_12h",
    "momentum_24h",
    "sentiment_positive",
    "sentiment_negative",
    "sentiment_neutral",
    "sentiment_compound",
    "sentiment_count",
    "sentiment_relevance",
    "sentiment_strength",
]


def _to_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def _safe_div(numerator: pd.Series, denominator: pd.Series, default: float = 0.0) -> pd.Series:
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan).fillna(default)


def _as_series(value, index=None) -> pd.Series:
    if isinstance(value, pd.Series):
        return pd.to_numeric(value, errors="coerce").fillna(0.0)
    return pd.Series([value], index=index if index is not None else [0], dtype=float).fillna(0.0)


def symbol_code_value(symbol: str) -> float:
    if symbol is None:
        return 0.0
    return float(sum((idx + 1) * ord(char) for idx, char in enumerate(str(symbol).upper())) % 10000)


def trend_strength_signal(adx, sma_20, sma_50, close, atr_ratio=None):
    adx_series = _as_series(adx)
    close_series = _as_series(close, index=adx_series.index).replace(0, np.nan)
    sma_20_series = _as_series(sma_20, index=adx_series.index)
    sma_50_series = _as_series(sma_50, index=adx_series.index)

    if atr_ratio is None:
        atr_series = pd.Series(MIN_THRESHOLD_FLOOR, index=adx_series.index, dtype=float)
    else:
        atr_series = _as_series(atr_ratio, index=adx_series.index)
    atr_series = atr_series.clip(lower=MIN_THRESHOLD_FLOOR)

    adx_component = (adx_series / 100.0).clip(lower=0.0, upper=1.0)
    trend_gap = ((sma_20_series - sma_50_series).abs() / close_series).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gap_component = (trend_gap / atr_series).clip(lower=0.0, upper=1.0)
    strength = (0.5 * adx_component + 0.5 * gap_component).clip(lower=0.0, upper=1.0)

    if any(isinstance(value, pd.Series) for value in (adx, sma_20, sma_50, close, atr_ratio)):
        return strength
    return float(strength.iloc[0])


def adaptive_label_threshold(atr_ratio, trend_strength=0.0, floor: float = MIN_THRESHOLD_FLOOR):
    if isinstance(atr_ratio, pd.Series) or isinstance(trend_strength, pd.Series):
        atr_values = _as_series(atr_ratio)
        trend_values = _as_series(trend_strength, index=atr_values.index).clip(lower=0.0, upper=1.0)
        thresholds = np.maximum(atr_values.to_numpy(dtype=float) * (0.5 + trend_values.to_numpy(dtype=float)), floor)
        return pd.Series(thresholds, index=atr_values.index)

    try:
        value = float(pd.to_numeric(pd.Series([atr_ratio]), errors="coerce").fillna(0.0).iloc[0])
    except Exception:
        value = 0.0
    try:
        trend_value = float(pd.to_numeric(pd.Series([trend_strength]), errors="coerce").fillna(0.0).iloc[0])
    except Exception:
        trend_value = 0.0
    trend_value = min(max(trend_value, 0.0), 1.0)
    return float(max(value * (0.5 + trend_value), floor))


def _load_frame(query: str, symbols: Sequence[str]) -> pd.DataFrame:
    return pd.read_sql_query(query, engine, params={"symbols": list(symbols)})


def load_postgres_training_frame(symbols: Iterable[str], threshold: float = MIN_THRESHOLD_FLOOR, min_rows_per_symbol: int = 200) -> pd.DataFrame:
    init_db()
    symbols = list(dict.fromkeys(symbols))
    prices = _load_frame(PRICE_QUERY, symbols)
    technical = _load_frame(TECHNICAL_QUERY, symbols)
    sentiment = _load_frame(SENTIMENT_QUERY, symbols)

    if prices.empty:
        raise RuntimeError("No stock_prices rows were found for the requested symbols.")
    if technical.empty:
        raise RuntimeError("No technical_indicators rows were found for the requested symbols.")

    prices["timestamp"] = _to_utc(prices["timestamp"])
    prices["time_rounded"] = _to_utc(prices["time_rounded"]).dt.floor("5min")
    technical["timestamp"] = _to_utc(technical["timestamp"])
    technical["time_rounded"] = _to_utc(technical["time_rounded"]).dt.floor("5min")

    if not sentiment.empty:
        sentiment["time_rounded"] = _to_utc(sentiment["time_rounded"]).dt.floor("5min")
        sentiment = sentiment.sort_values(["symbol", "time_rounded"])
        sentiment["sentiment_compound"] = pd.to_numeric(sentiment["sentiment_compound"], errors="coerce").fillna(0.0)
        sentiment["sentiment_count"] = pd.to_numeric(sentiment["sentiment_count"], errors="coerce").fillna(0.0)
        sentiment["relevance_score"] = pd.to_numeric(sentiment["relevance_score"], errors="coerce").fillna(0.0)
        sentiment["latest_published_at"] = _to_utc(sentiment["latest_published_at"])
        sentiment["hours_since_publish"] = (
            (sentiment["time_rounded"] - sentiment["latest_published_at"]).dt.total_seconds() / 3600.0
        ).clip(lower=0.0)
        sentiment["recency_weight"] = np.exp(-sentiment["hours_since_publish"] / 24.0)
        sentiment["article_weight"] = np.log1p(sentiment["sentiment_count"])
        sentiment["sentiment_compound"] = (
            sentiment.groupby("symbol")["sentiment_compound"].transform(lambda s: s.rolling(12, min_periods=1).mean())
        )
        sentiment["sentiment_count"] = (
            sentiment.groupby("symbol")["sentiment_count"].transform(lambda s: s.rolling(12, min_periods=1).sum())
        )
        sentiment["sentiment_relevance"] = (
            sentiment.groupby("symbol")["relevance_score"].transform(lambda s: s.rolling(12, min_periods=1).mean())
        )
        sentiment["sentiment_strength"] = (
            sentiment["sentiment_compound"]
            * (sentiment["sentiment_relevance"] + 0.5)
            * sentiment["article_weight"].clip(lower=0.5)
            * sentiment["recency_weight"].clip(lower=0.2)
        )
        sentiment["sentiment_strength"] = sentiment["sentiment_strength"].clip(-1.0, 1.0)
        sentiment["sentiment_positive"] = sentiment["sentiment_strength"].clip(lower=0.0)
        sentiment["sentiment_negative"] = (-sentiment["sentiment_strength"]).clip(lower=0.0)
        sentiment["sentiment_neutral"] = (1.0 - sentiment["sentiment_strength"].abs()).clip(lower=0.0)
        sentiment["sentiment_compound"] = sentiment["sentiment_strength"]
    else:
        sentiment = pd.DataFrame(
            columns=[
                "symbol",
                "time_rounded",
                "sentiment_positive",
                "sentiment_negative",
                "sentiment_neutral",
                "sentiment_compound",
                "sentiment_count",
                "sentiment_relevance",
                "sentiment_strength",
            ]
        )

    prices = prices.sort_values(["symbol", "timestamp"])
    technical = technical.sort_values(["symbol", "timestamp"])

    merged = prices.merge(
        technical,
        on=["symbol", "timestamp", "time_rounded"],
        how="inner",
        suffixes=("", "_tech"),
    )
    if merged.empty:
        raise RuntimeError("Joining stock_prices and technical_indicators produced no rows.")

    if not sentiment.empty:
        merged_parts = []
        for symbol, symbol_prices in merged.groupby("symbol", sort=False):
            symbol_prices = symbol_prices.sort_values("time_rounded").copy()
            symbol_sentiment = sentiment[sentiment["symbol"] == symbol].sort_values("time_rounded").copy()
            if symbol_sentiment.empty:
                symbol_prices["sentiment_positive"] = 0.0
                symbol_prices["sentiment_negative"] = 0.0
                symbol_prices["sentiment_neutral"] = 1.0
                symbol_prices["sentiment_compound"] = 0.0
                symbol_prices["sentiment_count"] = 0.0
                symbol_prices["sentiment_relevance"] = 0.0
                symbol_prices["sentiment_strength"] = 0.0
                merged_parts.append(symbol_prices)
                continue

            aligned_symbol = pd.merge_asof(
                symbol_prices,
                symbol_sentiment.drop(columns=["symbol"]),
                on="time_rounded",
                direction="backward",
            )
            merged_parts.append(aligned_symbol)

        merged = pd.concat(merged_parts, axis=0, ignore_index=True)
    else:
        merged["sentiment_positive"] = 0.0
        merged["sentiment_negative"] = 0.0
        merged["sentiment_neutral"] = 1.0
        merged["sentiment_compound"] = 0.0
        merged["sentiment_count"] = 0.0
        merged["sentiment_relevance"] = 0.0
        merged["sentiment_strength"] = 0.0

    merged = merged.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    grouped = merged.groupby("symbol", group_keys=False)
    merged["symbol_code"] = merged["symbol"].map(symbol_code_value).astype(float)

    def _calc_adx(group):
        try:
            return ADXIndicator(group["high"], group["low"], group["close"], window=14).adx()
        except:
            return pd.Series(0.0, index=group.index)

    merged["adx"] = grouped.apply(_calc_adx).reset_index(level=0, drop=True)
    merged["return_12h"] = grouped["close"].pct_change(12)
    merged["return_24h"] = grouped["close"].pct_change(24)
    merged["high_distance"] = _safe_div(merged["high"], grouped["high"].transform(lambda s: s.rolling(24).max()))
    merged["low_distance"] = _safe_div(merged["low"], grouped["low"].transform(lambda s: s.rolling(24).min()))
    merged["sma_20_gap"] = _safe_div(merged["close"] - merged["sma_20"], merged["sma_20"])
    merged["sma_50_gap"] = _safe_div(merged["close"] - merged["sma_50"], merged["sma_50"])
    merged["ema_20_gap"] = _safe_div(merged["close"] - merged["ema_20"], merged["ema_20"])
    merged["ema_50_gap"] = _safe_div(merged["close"] - merged["ema_50"], merged["ema_50"])
    merged["atr_ratio"] = _safe_div(merged["atr"], merged["close"])
    merged["trend_strength"] = trend_strength_signal(
        merged["adx"],
        merged["sma_20"],
        merged["sma_50"],
        merged["close"],
        merged["atr_ratio"],
    )
    merged["bb_position"] = _safe_div(
        merged["close"] - merged["bb_lower"],
        (merged["bb_upper"] - merged["bb_lower"]).replace(0, np.nan),
        default=0.5,
    )
    merged["obv_z"] = grouped["obv"].transform(lambda s: (s - s.rolling(20, min_periods=5).mean()) / s.rolling(20, min_periods=5).std())
    merged["hl_spread"] = _safe_div(merged["high"] - merged["low"], merged["close"])
    merged["oc_change"] = _safe_div(merged["close"] - merged["open"], merged["open"])
    merged["return_1h"] = grouped["close"].pct_change(1)
    merged["return_2h"] = grouped["close"].pct_change(2)
    merged["return_6h"] = grouped["close"].pct_change(6)
    merged["return_1h_lag1"] = grouped["return_1h"].shift(1)
    merged["return_1h_lag3"] = grouped["return_1h"].shift(3)
    merged["return_12h_lag1"] = grouped["return_12h"].shift(1)
    merged["rolling_return_mean_12h"] = grouped["return_1h"].transform(lambda s: s.rolling(12, min_periods=4).mean())
    merged["rolling_return_std_12h"] = grouped["return_1h"].transform(lambda s: s.rolling(12, min_periods=4).std())
    atr_scale = merged["atr_ratio"].clip(lower=MIN_THRESHOLD_FLOOR)
    merged["return_1h_atr_norm"] = _safe_div(merged["return_1h"], atr_scale)
    merged["return_6h_atr_norm"] = _safe_div(merged["return_6h"], atr_scale)
    merged["return_12h_atr_norm"] = _safe_div(merged["return_12h"], atr_scale)
    merged["rolling_return_mean_12h_atr_norm"] = _safe_div(merged["rolling_return_mean_12h"], atr_scale)
    merged["volatility_6h"] = grouped["return_1h"].transform(lambda s: s.rolling(6, min_periods=3).std())
    merged["volatility_24h"] = grouped["return_1h"].transform(lambda s: s.rolling(24, min_periods=8).std())
    merged["volatility_48h"] = grouped["return_1h"].transform(lambda s: s.rolling(48, min_periods=12).std())
    merged["momentum_4h"] = grouped["close"].pct_change(4)
    merged["momentum_6h"] = grouped["close"].pct_change(6)
    merged["momentum_12h"] = grouped["close"].pct_change(12)
    merged["momentum_12h_atr_norm"] = _safe_div(merged["momentum_12h"], atr_scale)
    merged["momentum_1d"] = grouped["close"].pct_change(24)
    merged["momentum_24h"] = grouped["close"].pct_change(24)
    merged["volume_spike"] = (merged["volume_ratio"] - 1.0).clip(lower=0.0)
    trend_gap = (merged["sma_20"] - merged["sma_50"]).abs()
    merged["market_regime"] = np.where(trend_gap > merged["atr_ratio"] * 2.0, 1.0, 0.0)
    merged["market_return_1h_mean"] = merged.groupby("timestamp")["return_1h"].transform("mean")
    merged["market_return_6h_mean"] = merged.groupby("timestamp")["return_6h"].transform("mean")
    merged["market_breadth_1h"] = merged.groupby("timestamp")["return_1h"].transform(lambda s: (s > 0).mean())
    merged["trend_direction"] = np.where(merged["sma_20"] > merged["sma_50"], 1.0, 0.0)
    merged["return_5d"] = grouped["close"].pct_change(5)
    merged["macd_histogram"] = merged["macd"] - merged["macd_signal"]
    merged["atr_zscore"] = grouped["atr"].transform(lambda s: (s - s.rolling(24, min_periods=8).mean()) / s.rolling(24, min_periods=8).std())
    merged["bb_squeeze"] = (merged["bb_width"] < merged.groupby("symbol")["bb_width"].transform(lambda s: s.rolling(24, min_periods=8).median())).astype(float)

    merged["rsi_momentum_inter"] = merged["rsi"] * merged["momentum_6h"]
    merged["macd_trend_inter"] = merged["macd"] * merged["adx"]
    merged["volatility_breakout_temp"] = merged["bb_width"] * merged["atr_ratio"]
    merged["volume_breakout_inter"] = merged["volume_ratio"] * merged["volatility_breakout_temp"]

    merged["future_close"] = grouped["close"].shift(-LABEL_HORIZON_STEPS)
    merged["future_log_return"] = np.log(merged["future_close"] / merged["close"])
    merged["future_return"] = np.expm1(merged["future_log_return"])
    merged["adaptive_threshold"] = adaptive_label_threshold(
        merged["atr_ratio"],
        merged["trend_strength"],
        floor=threshold,
    )

    merged[FEATURE_COLUMNS] = merged.groupby("symbol")[FEATURE_COLUMNS].ffill()
    merged = merged.replace([np.inf, -np.inf], np.nan)
    merged = merged.dropna(subset=["future_log_return", "adaptive_threshold"]).copy()
    
    # NEW LABELING LOGIC
    # Identify HOLD samples (movements < 0.01)
    merged["is_hold"] = (merged["future_log_return"].abs() < 0.01).astype(int)
    
    # We still use the sign to determine the directional classification (for binary models)
    merged["target_label"] = (merged["future_log_return"] > 0).astype(int)
    
    merged["move_strength"] = merged["future_log_return"].abs() / merged["adaptive_threshold"].replace(0, np.nan)
    merged["move_strength"] = pd.to_numeric(merged["move_strength"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    counts = merged.groupby("symbol").size()
    keep_symbols = counts[counts >= min_rows_per_symbol].index.tolist()
    merged = merged[merged["symbol"].isin(keep_symbols)].copy()

    if merged.empty:
        raise RuntimeError("No symbols had enough aligned rows after preprocessing.")

    class_counts = merged["target_label"].value_counts().to_dict()
    logger.info(
        "Loaded %s aligned rows across %s symbols from PostgreSQL with %sh horizon and class counts %s. Move strength mean=%.3f median=%.3f.",
        len(merged),
        merged["symbol"].nunique(),
        LABEL_HORIZON_STEPS,
        class_counts,
        float(merged["move_strength"].mean()),
        float(merged["move_strength"].median()),
    )
    return merged.reset_index(drop=True)
