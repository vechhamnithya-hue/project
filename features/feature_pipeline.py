import logging
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from ta.momentum import RSIIndicator, StochRSIIndicator
from ta.trend import ADXIndicator, EMAIndicator, MACD, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from ta.volume import OnBalanceVolumeIndicator, VolumeWeightedAveragePrice

from core.config_stocks import STOCKS
from core.database import fetch_market_data, save_technical_indicators
from models.training_dataset import MIN_THRESHOLD_FLOOR, adaptive_label_threshold, symbol_code_value, trend_strength_signal

logger = logging.getLogger(__name__)

MODEL_DIR = "models"
PIPELINE_META_PATH = os.path.join(MODEL_DIR, "pipeline_meta.pkl")
PROXY_ENV_KEYS = [
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "GIT_HTTP_PROXY",
    "GIT_HTTPS_PROXY",
]

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
TECHNICAL_COLUMNS = [
    "rsi",
    "macd",
    "macd_signal",
    "bb_width",
    "bb_position",
    "sma_20_gap",
    "sma_50_gap",
    "ema_20_gap",
    "ema_50_gap",
    "obv_z",
    "atr",
    "atr_ratio",
    "trend_strength",
    "volume_ratio",
    "volume_spike",
    "return_1d",
    "return_3d",
    "rsi_slope",
    "return_1h",
    "return_2h",
    "return_6h",
    "return_12h",
    "return_12h_lag1",
    "return_1h_atr_norm",
    "return_6h_atr_norm",
    "return_12h_atr_norm",
    "rolling_return_mean_12h_atr_norm",
    "return_24h",
    "return_1h_lag1",
    "return_1h_lag3",
    "rolling_return_mean_12h",
    "rolling_return_std_12h",
    "volatility_6h",
    "volatility_24h",
    "volatility_48h",
    "momentum_6h",
    "momentum_4h",
    "momentum_12h",
    "momentum_12h_atr_norm",
    "momentum_1d",
    "momentum_24h",
    "market_regime",
    "market_return_1h_mean",
    "market_return_6h_mean",
    "market_breadth_1h",
    "trend_direction",
    "return_5d",
    "macd_histogram",
    "adx",
    "atr_zscore",
    "bb_squeeze",
    "high_distance",
    "low_distance",
    "rsi_momentum_inter",
    "macd_trend_inter",
    "volume_breakout_inter",
]
SENTIMENT_COLUMNS = [
    "sentiment_positive",
    "sentiment_negative",
    "sentiment_neutral",
    "sentiment_compound",
    "sentiment_count",
    "sentiment_relevance",
    "sentiment_strength",
]
ALL_FEATURE_COLUMNS = TECHNICAL_COLUMNS + SENTIMENT_COLUMNS
TECHNICAL_STATE_COLUMNS = ["sma_20", "sma_50", "ema_20", "ema_50"]
LABEL_MAP = {"SELL": 0, "BUY": 1}
INVERSE_LABEL_MAP = {0: "SELL", 1: "BUY"}
FUTURE_RETURN_THRESHOLD = MIN_THRESHOLD_FLOOR
MIN_HISTORY_ROWS = 220
LIVE_LABEL_HORIZON_STEPS = 4


@dataclass
class PipelineArtifacts:
    scaler: StandardScaler
    feature_columns: List[str]
    technical_columns: List[str]
    sentiment_columns: List[str]
    fill_values: Dict[str, float]
    threshold: float
    ensemble_weights: Dict[str, float]
    decision_weights: Dict[str, float]
    symbol_to_code: Dict[str, int] | None = None
    ensemble_signal_margin: float = 0.1
    ensemble_return_scale: float = 1.0
    ensemble_hold_margin: float = 0.0
    ensemble_sharpen_factor: float = 1.5
    hold_confidence_threshold: float = 0.15
    strong_confidence_threshold: float = 0.60
    stacking_blend: float = 0.65
    buy_probability_threshold: float = 0.42


def prepare_market_environment() -> None:
    for key in PROXY_ENV_KEYS:
        os.environ.pop(key, None)

    cache_dir = os.path.join(os.getcwd(), ".yfinance-cache")
    os.makedirs(cache_dir, exist_ok=True)
    if hasattr(yf, "set_tz_cache_location"):
        yf.set_tz_cache_location(cache_dir)


def normalize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)

    clean = df.copy()
    if isinstance(clean.columns, pd.MultiIndex):
        clean.columns = clean.columns.get_level_values(0)

    rename_map = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
    }
    clean = clean.rename(columns=rename_map)
    clean = clean[[column for column in PRICE_COLUMNS if column in clean.columns]].copy()
    for column in PRICE_COLUMNS:
        if column not in clean.columns:
            clean[column] = np.nan

    clean = clean[PRICE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    clean = clean.dropna(subset=["Open", "High", "Low", "Close"])
    clean["Volume"] = clean["Volume"].fillna(0.0)
    clean.index = pd.to_datetime(clean.index, utc=True, errors="coerce")
    clean = clean[~clean.index.isna()].sort_index()
    return clean


def download_market_data(symbol: str, period: str = "730d", interval: str = "1h") -> pd.DataFrame:
    prepare_market_environment()
    df = yf.download(
        symbol,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    return normalize_ohlcv_columns(df)


def round_time_index(index_like) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(index_like)
    if index.tz is None:
        index = index.tz_localize("UTC")
    else:
        index = index.tz_convert("UTC")
    return index.floor("5min")


def _safe_ratio(numerator: pd.Series, denominator: pd.Series, default: float = 0.0) -> pd.Series:
    ratio = numerator / denominator.replace(0, np.nan)
    return ratio.replace([np.inf, -np.inf], np.nan).fillna(default)


def load_price_history(symbol: str, limit: int | None = None) -> pd.DataFrame:
    prices = fetch_market_data(symbol, limit=limit)
    if prices.empty:
        prices = download_market_data(symbol, period="730d", interval="1h")
    else:
        span_days = (prices.index.max() - prices.index.min()).days if len(prices.index) else 0
        if span_days < 430:
            prices = download_market_data(symbol, period="730d", interval="1h")
    prices = normalize_ohlcv_columns(prices)
    if limit is not None and len(prices) > limit:
        prices = prices.tail(limit)
    return prices


def _tracked_symbols() -> List[str]:
    return list(dict.fromkeys(sum(STOCKS.values(), [])))


@lru_cache(maxsize=4)
def load_market_proxy_frame(limit: int = 3000) -> pd.DataFrame:
    frames = []
    for tracked_symbol in _tracked_symbols():
        prices = load_price_history(tracked_symbol, limit=limit)
        if prices.empty or len(prices) < 32:
            continue

        close = prices["Close"]
        proxy_frame = pd.DataFrame(
            {
                "time_rounded": round_time_index(prices.index),
                "market_return_1h_source": close.pct_change(1),
                "market_return_6h_source": close.pct_change(6),
            }
        )
        proxy_frame["market_breadth_source"] = (proxy_frame["market_return_1h_source"] > 0).astype(float)
        frames.append(proxy_frame)

    if not frames:
        return pd.DataFrame(columns=["time_rounded", "market_return_1h_mean", "market_return_6h_mean", "market_breadth_1h"])

    combined = pd.concat(frames, ignore_index=True)
    market_proxy = (
        combined.groupby("time_rounded", as_index=False)
        .agg(
            market_return_1h_mean=("market_return_1h_source", "mean"),
            market_return_6h_mean=("market_return_6h_source", "mean"),
            market_breadth_1h=("market_breadth_source", "mean"),
        )
        .sort_values("time_rounded")
    )
    return market_proxy


def build_technical_indicator_frame(symbol: str, prices: pd.DataFrame) -> pd.DataFrame:
    try:
        prices = normalize_ohlcv_columns(prices)
        if prices.empty or len(prices) < MIN_HISTORY_ROWS:
            return pd.DataFrame()

        close = prices["Close"]
        high = prices["High"]
        low = prices["Low"]
        volume = prices["Volume"]

        macd_obj = MACD(close, window_slow=26, window_fast=12, window_sign=9)
        bb = BollingerBands(close, window=20, window_dev=2)
        atr = AverageTrueRange(high, low, close, window=14).average_true_range()
        sma_20 = SMAIndicator(close, window=20).sma_indicator()
        sma_50 = SMAIndicator(close, window=50).sma_indicator()
        ema_20 = EMAIndicator(close, window=20).ema_indicator()
        ema_50 = EMAIndicator(close, window=50).ema_indicator()
        obv = OnBalanceVolumeIndicator(close, volume).on_balance_volume()

        frame = pd.DataFrame(index=prices.index)
        frame["symbol"] = symbol
        frame["symbol_code"] = symbol_code_value(symbol)
        frame["timestamp"] = prices.index
        frame["time_rounded"] = round_time_index(prices.index)
        frame["close"] = close
        frame["rsi"] = RSIIndicator(close, window=14).rsi()
        frame["macd"] = _safe_ratio(macd_obj.macd(), close)
        frame["macd_signal"] = _safe_ratio(macd_obj.macd_signal(), close)
        frame["adx"] = ADXIndicator(high, low, close, window=14).adx()
        frame["bb_upper"] = bb.bollinger_hband()
        frame["bb_lower"] = bb.bollinger_lband()
        frame["bb_width"] = bb.bollinger_wband() / 100.0
        frame["sma_20"] = sma_20
        frame["sma_50"] = sma_50
        frame["ema_20"] = ema_20
        frame["ema_50"] = ema_50
        frame["sma_20_gap"] = _safe_ratio(close - sma_20, sma_20)
        frame["sma_50_gap"] = _safe_ratio(close - sma_50, sma_50)
        frame["ema_20_gap"] = _safe_ratio(close - ema_20, ema_20)
        frame["ema_50_gap"] = _safe_ratio(close - ema_50, ema_50)
        frame["obv"] = obv
        frame["obv_z"] = _safe_ratio(obv - obv.rolling(20).mean(), obv.rolling(20).std(), 0.0)
        frame["atr"] = atr
        frame["atr_ratio"] = _safe_ratio(atr, close)
        frame["volume_ratio"] = _safe_ratio(volume, volume.rolling(20).mean(), 1.0)
        frame["volume_spike"] = (frame["volume_ratio"] - 1.0).clip(lower=0.0)
        frame["ma20_ratio"] = _safe_ratio(close, sma_20, 1.0)
        frame["ma50_ratio"] = _safe_ratio(close, sma_50, 1.0)
        frame["ema20_ratio"] = _safe_ratio(close, ema_20, 1.0)
        frame["ema50_ratio"] = _safe_ratio(close, ema_50, 1.0)
        frame["return_1d"] = close.pct_change(1)
        frame["return_3d"] = close.pct_change(3)
        frame["return_5d"] = close.pct_change(5)
        frame["momentum"] = close.pct_change(5)
        frame["volatility"] = close.pct_change().rolling(14).std()
        vwap = VolumeWeightedAveragePrice(high, low, close, volume).volume_weighted_average_price()
        frame["vwap_deviation"] = _safe_ratio(close - vwap, vwap)
        frame["stoch_rsi"] = StochRSIIndicator(close, window=14).stochrsi()
        frame["trend_strength"] = trend_strength_signal(frame["adx"], sma_20, sma_50, close, frame["atr_ratio"])
        frame["return_1h"] = close.pct_change(1)  # Proxy for 1h return
        frame["return_2h"] = close.pct_change(2)  # Proxy for 2h return 
        frame["return_6h"] = close.pct_change(6)  # Proxy for 6h return
        frame["return_12h"] = close.pct_change(12)
        frame["return_1h_lag1"] = frame["return_1h"].shift(1)
        frame["return_1h_lag3"] = frame["return_1h"].shift(3)
        frame["return_12h_lag1"] = frame["return_12h"].shift(1)
        frame["rolling_return_mean_12h"] = frame["return_1h"].rolling(12, min_periods=4).mean()
        frame["rolling_return_std_12h"] = frame["return_1h"].rolling(12, min_periods=4).std()
        atr_scale = frame["atr_ratio"].clip(lower=MIN_THRESHOLD_FLOOR)
        frame["return_1h_atr_norm"] = _safe_ratio(frame["return_1h"], atr_scale)
        frame["return_6h_atr_norm"] = _safe_ratio(frame["return_6h"], atr_scale)
        frame["return_12h_atr_norm"] = _safe_ratio(frame["return_12h"], atr_scale)
        frame["rolling_return_mean_12h_atr_norm"] = _safe_ratio(frame["rolling_return_mean_12h"], atr_scale)
        frame["volatility_6h"] = frame["return_1h"].rolling(6).std()
        frame["volatility_24h"] = frame["return_1h"].rolling(24).std()
        frame["volatility_48h"] = frame["return_1h"].rolling(48, min_periods=12).std()
        
        frame["momentum_4h"] = close.pct_change(4)
        frame["momentum_6h"] = close.pct_change(6)
        frame["momentum_12h"] = close.pct_change(12)
        frame["momentum_12h_atr_norm"] = _safe_ratio(frame["momentum_12h"], atr_scale)
        frame["momentum_1d"] = close.pct_change(24)
        frame["momentum_24h"] = close.pct_change(24)
        regime_strength = (sma_20 - sma_50).abs()
        frame["market_regime"] = np.where(regime_strength > frame["atr_ratio"] * 2.0, 1.0, 0.0)
        frame["trend_direction"] = np.where(sma_20 > sma_50, 1.0, 0.0)

        frame["momentum_strength"] = frame["return_3d"] * frame["volume_ratio"]
        frame["volatility_breakout"] = frame["bb_width"] * frame["atr_ratio"]
        frame["return_24h"] = close.pct_change(24)
        frame["atr_zscore"] = (frame["atr"] - frame["atr"].rolling(24, min_periods=8).mean()) / frame["atr"].rolling(24, min_periods=8).std()
        frame["bb_squeeze"] = (frame["bb_width"] < frame["bb_width"].rolling(24, min_periods=8).median()).astype(float)
        frame["high_distance"] = _safe_ratio(high, high.rolling(24).max())
        frame["low_distance"] = _safe_ratio(low, low.rolling(24).min())
        market_proxy = load_market_proxy_frame(min(max(len(prices), MIN_HISTORY_ROWS), 3000))
        if market_proxy.empty:
            frame["market_return_1h_mean"] = 0.0
            frame["market_return_6h_mean"] = 0.0
            frame["market_breadth_1h"] = 0.5
        else:
            frame = frame.merge(market_proxy, on="time_rounded", how="left")
            for column, default in (
                ("market_return_1h_mean", 0.0),
                ("market_return_6h_mean", 0.0),
                ("market_breadth_1h", 0.5),
            ):
                frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(default)

        # Defensive check before interactions
        required = ["rsi", "momentum_6h", "macd", "adx", "volume_ratio", "volatility_breakout"]
        for col in required:
            if col not in frame.columns:
                frame[col] = 0.0

        frame["rsi_momentum_inter"] = frame["rsi"] * frame["momentum_6h"]
        frame["macd_trend_inter"] = frame["macd"] * frame["adx"]
        frame["volume_breakout_inter"] = frame["volume_ratio"] * frame["volatility_breakout"]
        
        frame["return_1d_lag1"] = frame["return_1d"].shift(1)
        frame["volatility_lag1"] = frame["volatility"].shift(1)
        frame["rsi_lag1"] = frame["rsi"].shift(1)
        frame["macd_lag1"] = frame["macd"].shift(1)
        frame["rsi_slope"] = frame["rsi"] - frame["rsi_lag1"]
        
        frame["support_20d"] = low.rolling(20, min_periods=1).min()
        frame["resistance_20d"] = high.rolling(20, min_periods=1).max()
        
        def _detect_pattern(r):
            if pd.isna(r["macd"]) or pd.isna(r["macd_signal"]): return "Neutral"
            if r["macd"] > r["macd_signal"] and r["rsi"] < 40: return "Bullish Reversal"
            if r["macd"] < r["macd_signal"] and r["rsi"] > 60: return "Bearish Reversal"
            if r["macd"] > r["macd_signal"] and r["ma20_ratio"] > 1.0: return "Uptrend"
            if r["macd"] < r["macd_signal"] and r["ma20_ratio"] < 1.0: return "Downtrend"
            if r["bb_width"] < 0.05: return "Consolidation"
            return "Neutral"
            
        frame["pattern"] = frame.apply(_detect_pattern, axis=1)
        
        frame = frame.replace([np.inf, -np.inf], np.nan)
        
        # 1. Drop initial rows equal to the maximum rolling window (50)
        # Avoids data leakage from backward filling and mathematically corrects indicators.
        if len(frame) > 50:
            frame = frame.iloc[50:].copy()
            prices = prices.iloc[50:].copy()
            
        # 2. Forward fill (ffill) remaining NaNs (e.g., API gaps)
        frame = frame.ffill()
        
        # 3. Apply neutral fallback defaults ONLY as a final safeguard
        safe_defaults = {
            "rsi": 50.0, 
            "macd": 0.0, 
            "macd_signal": 0.0, 
            "atr": 0.0, 
            "atr_ratio": 0.0
        }
        frame = frame.fillna(value=safe_defaults)
        
        if "support_20d" in frame.columns and frame["support_20d"].isna().any():
            frame.loc[:, "support_20d"] = frame["support_20d"].fillna(prices["Close"])
        if "resistance_20d" in frame.columns and frame["resistance_20d"].isna().any():
            frame.loc[:, "resistance_20d"] = frame["resistance_20d"].fillna(prices["Close"])
            
        # Ensure strict cleanup
        frame = frame.fillna(0.0)

        return frame
    except Exception as e:
        logger.warning(f"Feature generation failed: {e}")
        return pd.DataFrame()

def persist_technical_frame(frame: pd.DataFrame) -> int:
    if frame.empty:
        return 0
        
    nan_count = frame.isna().sum().sum()
    if nan_count > 0:
        logger.warning(f"[Validation 1/3] DB Insert Safe-Guard: Found {nan_count} NaNs in technical indicators. Applying safe zero-fills.")
        frame = frame.fillna(0.0)
        
    records = frame[
        [
            "symbol",
            "timestamp",
            "time_rounded",
            "rsi",
            "macd",
            "macd_signal",
            "bb_upper",
            "bb_lower",
            "bb_width",
            "sma_20",
            "sma_50",
            "ema_20",
            "ema_50",
            "obv",
            "atr",
            "volume_ratio",
            "return_1d",
            "return_3d",
            "rsi_slope",
        ]
    ].to_dict(orient="records")
    return save_technical_indicators(records)


def compute_all_indicators(symbol: str, prices: pd.DataFrame) -> pd.DataFrame:
    return build_technical_indicator_frame(symbol, prices)


def backfill_technical_indicators(symbols: Iterable[str]) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for symbol in list(dict.fromkeys(symbols)):
        prices = load_price_history(symbol, limit=None)
        if prices.empty or len(prices) < MIN_HISTORY_ROWS:
            logger.warning("Skipping technical backfill for %s because price history is unavailable.", symbol)
            summary[symbol] = 0
            continue

        technical = compute_all_indicators(symbol, prices)
        inserted = persist_technical_frame(technical)
        summary[symbol] = int(inserted)
        logger.info("Backfilled %s technical rows for %s.", inserted, symbol)
    return summary


def label_from_return(value: float, threshold: float = FUTURE_RETURN_THRESHOLD) -> str:
    if pd.isna(value):
        return "HOLD"
    if value > threshold:
        return "BUY"
    if value < -threshold:
        return "SELL"
    return "HOLD"


def score_to_signal(score: float) -> str:
    if score > 0.6:
        return "BUY"
    if score < 0.4:
        return "SELL"
    return "HOLD"


def align_feature_sources(prices: pd.DataFrame, technical: pd.DataFrame, sentiment: pd.DataFrame, symbol: str) -> pd.DataFrame:
    base = normalize_ohlcv_columns(prices).copy()
    if base.empty:
        return pd.DataFrame()

    index_name = base.index.name or "timestamp"
    base = base.reset_index().rename(columns={index_name: "timestamp", "index": "timestamp"})
    base["symbol"] = symbol
    base["symbol_code"] = symbol_code_value(symbol)
    base["time_rounded"] = round_time_index(base["timestamp"])

    technical = technical.copy()
    if technical.empty:
        technical = pd.DataFrame(columns=["symbol", "time_rounded"] + TECHNICAL_STATE_COLUMNS + TECHNICAL_COLUMNS)
    else:
        for column in TECHNICAL_STATE_COLUMNS + TECHNICAL_COLUMNS + ["support_20d", "resistance_20d", "pattern"]:
            if column not in technical.columns:
                technical[column] = np.nan
        technical = technical[
            ["symbol", "time_rounded", "support_20d", "resistance_20d", "pattern"] + TECHNICAL_STATE_COLUMNS + TECHNICAL_COLUMNS
        ].copy()

    sentiment = sentiment.copy()
    if sentiment.empty:
        sentiment = pd.DataFrame(columns=["symbol", "time_rounded"] + SENTIMENT_COLUMNS)
    else:
        for column in SENTIMENT_COLUMNS:
            if column not in sentiment.columns:
                sentiment[column] = np.nan
        sentiment = sentiment[["symbol", "time_rounded"] + SENTIMENT_COLUMNS].copy()

    merged = (
        base.merge(technical, on=["symbol", "time_rounded"], how="left")
        .merge(sentiment, on=["symbol", "time_rounded"], how="left")
        .sort_values(["symbol", "timestamp"])
    )
    
    # Avoid _x and _y suffix duplication KeyError when technical already has these columns
    cols_to_drop = ["market_return_1h_mean", "market_return_6h_mean", "market_breadth_1h"]
    merged.drop(columns=[col for col in cols_to_drop if col in merged.columns], inplace=True)

    market_proxy = load_market_proxy_frame(min(max(len(base), MIN_HISTORY_ROWS), 3000))
    if market_proxy.empty:
        merged["market_return_1h_mean"] = 0.0
        merged["market_return_6h_mean"] = 0.0
        merged["market_breadth_1h"] = 0.5
    else:
        merged = merged.merge(market_proxy, on="time_rounded", how="left")
        for column, default in (
            ("market_return_1h_mean", 0.0),
            ("market_return_6h_mean", 0.0),
            ("market_breadth_1h", 0.5),
        ):
            merged[column] = pd.to_numeric(merged[column], errors="coerce").fillna(default)

    merged[TECHNICAL_STATE_COLUMNS + TECHNICAL_COLUMNS + SENTIMENT_COLUMNS + ["support_20d", "resistance_20d", "pattern"]] = (
        merged.groupby("symbol")[TECHNICAL_STATE_COLUMNS + TECHNICAL_COLUMNS + SENTIMENT_COLUMNS + ["support_20d", "resistance_20d", "pattern"]].ffill()
    )
    merged["return_1h"] = merged["Close"].pct_change(1)
    merged["return_2h"] = merged["Close"].pct_change(2)
    merged["return_6h"] = merged["Close"].pct_change(6)
    merged["return_12h"] = merged["Close"].pct_change(12)
    merged["return_1h_lag1"] = merged["return_1h"].shift(1)
    merged["return_1h_lag3"] = merged["return_1h"].shift(3)
    merged["return_12h_lag1"] = merged["return_12h"].shift(1)
    merged["rolling_return_mean_12h"] = merged["return_1h"].rolling(12, min_periods=4).mean()
    merged["rolling_return_std_12h"] = merged["return_1h"].rolling(12, min_periods=4).std()
    atr_scale = merged["atr_ratio"].clip(lower=MIN_THRESHOLD_FLOOR)
    merged["return_1h_atr_norm"] = _safe_ratio(merged["return_1h"], atr_scale)
    merged["return_6h_atr_norm"] = _safe_ratio(merged["return_6h"], atr_scale)
    merged["return_12h_atr_norm"] = _safe_ratio(merged["return_12h"], atr_scale)
    merged["rolling_return_mean_12h_atr_norm"] = _safe_ratio(merged["rolling_return_mean_12h"], atr_scale)
    merged["volatility_6h"] = merged["return_1h"].rolling(6, min_periods=3).std()
    merged["volatility_24h"] = merged["return_1h"].rolling(24, min_periods=8).std()
    merged["volatility_48h"] = merged["return_1h"].rolling(48, min_periods=12).std()
    merged["momentum_4h"] = merged["Close"].pct_change(4)
    merged["momentum_6h"] = merged["Close"].pct_change(6)
    merged["momentum_12h"] = merged["Close"].pct_change(12)
    merged["momentum_12h_atr_norm"] = _safe_ratio(merged["momentum_12h"], atr_scale)
    merged["momentum_1d"] = merged["Close"].pct_change(24)
    merged["momentum_24h"] = merged["Close"].pct_change(24)
    merged["trend_strength"] = trend_strength_signal(
        merged["adx"],
        merged["sma_20"],
        merged["sma_50"],
        merged["Close"],
        merged["atr_ratio"],
    )
    trend_gap = (merged["sma_20"] - merged["sma_50"]).abs()
    merged["market_regime"] = np.where(trend_gap > merged["atr_ratio"] * 2.0, 1.0, 0.0)
    merged["trend_direction"] = np.where(merged["sma_20"] > merged["sma_50"], 1.0, 0.0)
    merged["return_5d"] = merged["Close"].pct_change(5)
    merged["macd_histogram"] = merged["macd"] - merged["macd_signal"]
    merged["volume_spike"] = (merged["volume_ratio"] - 1.0).clip(lower=0.0)
    merged["atr_zscore"] = (merged["atr"] - merged["atr"].rolling(24, min_periods=8).mean()) / merged["atr"].rolling(24, min_periods=8).std()
    merged["bb_squeeze"] = (merged["bb_width"] < merged["bb_width"].rolling(24, min_periods=8).median()).astype(float)
    merged["future_return"] = merged["Close"].shift(-LIVE_LABEL_HORIZON_STEPS) / merged["Close"] - 1.0
    merged["future_log_return"] = np.log(merged["Close"].shift(-LIVE_LABEL_HORIZON_STEPS) / merged["Close"])
    merged["adaptive_threshold"] = adaptive_label_threshold(merged["atr_ratio"], merged["trend_strength"])
    merged["target_label"] = np.where(
        merged["future_log_return"] > merged["adaptive_threshold"],
        "BUY",
        np.where(merged["future_log_return"] < -merged["adaptive_threshold"], "SELL", "HOLD"),
    )
    return merged


def build_aligned_symbol_dataset(symbol: str, sentiment_builder) -> pd.DataFrame:
    prices = load_price_history(symbol, limit=None)
    if prices.empty or len(prices) < MIN_HISTORY_ROWS:
        return pd.DataFrame()

    technical = compute_all_indicators(symbol, prices)
    persist_technical_frame(technical)
    sentiment = sentiment_builder(symbol, prices.index)
    return align_feature_sources(prices, technical, sentiment, symbol)


def compute_fill_values(train_df: pd.DataFrame, feature_columns: Iterable[str]) -> Dict[str, float]:
    fills = {}
    for column in feature_columns:
        series = pd.to_numeric(train_df[column], errors="coerce")
        fills[column] = float(series.median()) if series.notna().any() else 0.0
    return fills


def fill_missing(df: pd.DataFrame, fill_values: Dict[str, float], feature_columns: Iterable[str]) -> pd.DataFrame:
    clean = df.copy()
    for column in feature_columns:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
        clean[column] = clean[column].fillna(fill_values[column])
    return clean


def fit_scaler(train_df: pd.DataFrame, feature_columns: List[str]) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(train_df[feature_columns])
    return scaler


def transform_features(df: pd.DataFrame, scaler: StandardScaler, feature_columns: List[str]) -> pd.DataFrame:
    transformed = scaler.transform(df[feature_columns])
    return pd.DataFrame(transformed, index=df.index, columns=feature_columns)


def save_pipeline_artifacts(artifacts: PipelineArtifacts) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(artifacts, PIPELINE_META_PATH)


@lru_cache(maxsize=1)
def load_pipeline_artifacts() -> PipelineArtifacts:
    import sys
    if 'feature_pipeline' not in sys.modules:
        sys.modules['feature_pipeline'] = sys.modules[__name__]
    if not os.path.exists(PIPELINE_META_PATH):
        raise RuntimeError("Pipeline artifacts are missing. Run train_model.py first.")
    return joblib.load(PIPELINE_META_PATH)


def build_live_feature_row(symbol: str, sentiment_builder, mode="LIVE") -> Optional[pd.Series]:
    assert mode == "LIVE", "build_live_feature_row is exclusively for LIVE mode."
    
    # Strictly fetch live API data, bypassing PostgreSQL history
    prices = download_market_data(symbol, period="5d", interval="5m")
    
    if prices.empty or len(prices) < MIN_HISTORY_ROWS:
        return None

    technical = compute_all_indicators(symbol, prices)
    persist_technical_frame(technical)
    sentiment = sentiment_builder(symbol, prices.index, mode=mode)
    aligned = align_feature_sources(prices, technical, sentiment, symbol)
    if aligned.empty:
        return None
    return aligned.iloc[-1]
