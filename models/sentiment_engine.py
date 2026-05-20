import logging
import time
import re
from datetime import datetime, timezone
from threading import RLock
from typing import Dict, List, Iterable

import numpy as np
import pandas as pd
import yfinance as yf
from textblob import TextBlob
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from core.database import SessionLocal, save_news_sentiment
from features.feature_pipeline import prepare_market_environment, round_time_index
from core.models import NewsSentiment

logger = logging.getLogger(__name__)

POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05
ROLLING_WINDOWS = 3
CACHE_DURATION_SECONDS = 3600

_sentiment_cache = {}
_cache_lock = RLock()

def _signal_from_weighted_sentiment(weighted_sentiment: float) -> str:
    if weighted_sentiment > POSITIVE_THRESHOLD:
        return "BUY"
    if weighted_sentiment < NEGATIVE_THRESHOLD:
        return "SELL"
    return "HOLD"

def _label_from_weighted_sentiment(weighted_sentiment: float) -> str:
    if weighted_sentiment > POSITIVE_THRESHOLD:
        return "Positive"
    if weighted_sentiment < NEGATIVE_THRESHOLD:
        return "Negative"
    return "Neutral"

_finbert_tokenizer = None
_finbert_model = None
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def get_finbert():
    global _finbert_tokenizer, _finbert_model
    if _finbert_tokenizer is None or _finbert_model is None:
        logger.info("Loading ProsusAI/finbert model onto %s...", device)
        _finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        _finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").to(device)
        _finbert_model.eval()
    return _finbert_tokenizer, _finbert_model

def fetch_and_store_news(symbol: str) -> Dict[str, object]:
    global _sentiment_cache
    
    now = time.monotonic()
    
    with _cache_lock:
        if symbol in _sentiment_cache:
            saved_time, snapshot = _sentiment_cache[symbol]
            if now - saved_time < CACHE_DURATION_SECONDS:
                return snapshot
                
    prepare_market_environment()
    
    try:
        ticker = yf.Ticker(symbol)
        news = ticker.news
    except Exception as exc:
        logger.warning("Failed to fetch yfinance news for %s: %s", symbol, exc)
        return {
            "available": False,
            "score": None,
            "weighted_score": None,
            "signal": "UNAVAILABLE",
            "label": "UNAVAILABLE",
            "source": "yfinance_error",
            "article_count": 0,
            "reason": str(exc),
        }

    if not news:
        snapshot = {
            "available": True,
            "score": 0.0,
            "weighted_score": 0.0,
            "signal": "HOLD",
            "label": "Neutral",
            "source": "yfinance_empty",
            "article_count": 0,
            "stock_article_count": 0,
            "market_article_count": 0,
            "reason": "fallback_no_news",
        }
        with _cache_lock:
            _sentiment_cache[symbol] = (now, snapshot)
        return snapshot

    records = []
    total_sentiment = 0.0

    url_pattern = re.compile(r"https?://\S+|www\.\S+")
    
    clean_texts = []
    legacy_scores = []
    raw_articles = []

    for article in news:
        headline = article.get("title", "")
        summary = article.get("summary", "")
        text = f"{headline} {summary}"
        
        clean_text = url_pattern.sub('', text).strip()
        clean_texts.append(clean_text)
        raw_articles.append(article)
        
        legacy_scores.append(TextBlob(clean_text).sentiment.polarity)

    finbert_scores = []
    start_time = time.time()
    
    if clean_texts:
        tokenizer, model = get_finbert()
        batch_size = 16
        
        for i in range(0, len(clean_texts), batch_size):
            batch = clean_texts[i:i+batch_size]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            
            with torch.no_grad():
                outputs = model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                
            for prob in probs:
                pos_p = prob[2].item()
                neg_p = prob[0].item()
                neu_p = prob[1].item()
                
                max_prob = max(pos_p, neg_p, neu_p)
                if max_prob < 0.55:
                    finbert_scores.append(0.0)
                else:
                    finbert_scores.append(pos_p - neg_p)
                    
        latency = time.time() - start_time
        logger.info("FinBERT processed %d articles for %s in %.2fs (Avg score: %.4f)", len(clean_texts), symbol, latency, np.mean(finbert_scores))
    
    for i, article in enumerate(raw_articles):
        score = finbert_scores[i]
        legacy_score = legacy_scores[i]
        total_sentiment += score
        
        pub_time = article.get("providerPublishTime")
        if pub_time:
            published_at = pd.to_datetime(pub_time, unit="s", utc=True)
        else:
            published_at = pd.Timestamp.now(tz="UTC")
            
        payload = {"raw_article": article, "finbert_score": score, "legacy_textblob_score": legacy_score}
            
        records.append({
            "symbol": symbol,
            "headline": article.get("title", ""),
            "summary": article.get("summary", ""),
            "sentiment_score": float(score),
            "relevance_score": 1.0,
            "sentiment_label": _label_from_weighted_sentiment(score),
            "published_at": published_at,
            "timestamp_rounded": published_at.floor("5min"),
            "source": "yfinance_finbert",
            "raw_payload": payload,
        })
        
    if records:
        save_news_sentiment(records)
        
    avg_score = total_sentiment / max(len(news), 1)
    weighted_score = avg_score * min(1.5, 0.5 + len(news) * 0.1)
    
    snapshot = {
        "available": True,
        "score": round(avg_score, 4),
        "weighted_score": round(weighted_score, 4),
        "signal": _signal_from_weighted_sentiment(weighted_score),
        "label": _label_from_weighted_sentiment(weighted_score),
        "source": "yfinance_finbert",
        "article_count": len(news),
        "stock_article_count": len(news),
        "market_article_count": 0,
        "reason": "ok",
    }
    
    with _cache_lock:
        _sentiment_cache[symbol] = (now, snapshot)
        
    return snapshot

def build_sentiment_aggregate(symbol: str, price_index, mode="LIVE") -> pd.DataFrame:
    live_status = fetch_and_store_news(symbol)

    base_index = pd.DatetimeIndex(price_index)
    if base_index.tz is None:
        base_index = base_index.tz_localize("UTC")
    else:
        base_index = base_index.tz_convert("UTC")

    if mode == "LIVE":
        fallback_score = 0.0 if live_status["weighted_score"] is None else float(live_status["weighted_score"])
        return pd.DataFrame(
            {
                "symbol": symbol,
                "time_rounded": round_time_index(base_index),
                "sentiment_positive": max(fallback_score, 0.0),
                "sentiment_negative": max(-fallback_score, 0.0),
                "sentiment_neutral": max(0.0, 1.0 - abs(fallback_score)),
                "sentiment_compound": fallback_score,
                "sentiment_count": float(live_status["article_count"]),
                "relevance_score": 1.0 if live_status["article_count"] else 0.0,
                "weighted_sentiment": fallback_score,
                "sentiment_relevance": 1.0 if live_status["article_count"] else 0.0,
                "sentiment_strength": fallback_score,
                "sentiment_signal": live_status["signal"] if live_status["available"] else "UNAVAILABLE",
                "sentiment_available": bool(live_status["available"]),
            }
        )

    db = SessionLocal()
    try:
        rows = (
            db.query(NewsSentiment)
            .filter(NewsSentiment.symbol == symbol)
            .order_by(NewsSentiment.published_at.asc())
            .all()
        )
    finally:
        db.close()

    if not rows:
        fallback_score = 0.0 if live_status["weighted_score"] is None else float(live_status["weighted_score"])
        return pd.DataFrame(
            {
                "symbol": symbol,
                "time_rounded": round_time_index(base_index),
                "sentiment_positive": max(fallback_score, 0.0),
                "sentiment_negative": max(-fallback_score, 0.0),
                "sentiment_neutral": max(0.0, 1.0 - abs(fallback_score)),
                "sentiment_compound": fallback_score,
                "sentiment_count": float(live_status["article_count"]),
                "relevance_score": 1.0 if live_status["article_count"] else 0.0,
                "weighted_sentiment": fallback_score,
                "sentiment_relevance": 1.0 if live_status["article_count"] else 0.0,
                "sentiment_strength": fallback_score,
                "sentiment_signal": live_status["signal"] if live_status["available"] else "UNAVAILABLE",
                "sentiment_available": bool(live_status["available"]),
            }
        )

    sentiment_df = pd.DataFrame(
        [
            {
                "symbol": row.symbol,
                "time_rounded": pd.Timestamp(row.timestamp_rounded).tz_convert("UTC")
                if pd.Timestamp(row.timestamp_rounded).tzinfo
                else pd.Timestamp(row.timestamp_rounded).tz_localize("UTC"),
                "sentiment_score": float(row.sentiment_score),
                "relevance_score": float(row.relevance_score or 0.0),
                "sentiment_count": float(row.article_count or 1.0),
            }
            for row in rows
        ]
    ).sort_values(["symbol", "time_rounded"]).reset_index(drop=True)

    sentiment_df["sentiment_score"] = (
        sentiment_df.groupby("symbol")["sentiment_score"].transform(lambda s: s.rolling(ROLLING_WINDOWS, min_periods=1).mean())
    )
    sentiment_df["hours_since_publish"] = (
        (pd.Timestamp.now(tz="UTC") - pd.to_datetime(sentiment_df["time_rounded"], utc=True)).dt.total_seconds() / 3600.0
    ).clip(lower=0.0)
    sentiment_df["recency_weight"] = np.exp(-sentiment_df["hours_since_publish"] * 0.10)
    sentiment_df["article_weight"] = np.log1p(sentiment_df["sentiment_count"].clip(lower=1.0))
    
    score = sentiment_df["sentiment_score"]
    attenuation = (score.abs() / 0.05).clip(upper=1.0)
    raw_multiplier = (sentiment_df["relevance_score"] + 0.5) * sentiment_df["article_weight"] * sentiment_df["recency_weight"].clip(lower=0.2)
    effective_multiplier = 1.0 + (raw_multiplier - 1.0) * attenuation
    sentiment_df["weighted_sentiment"] = score * effective_multiplier
    sentiment_df["sentiment_positive"] = sentiment_df["weighted_sentiment"].clip(lower=0.0)
    sentiment_df["sentiment_negative"] = (-sentiment_df["weighted_sentiment"]).clip(lower=0.0)
    sentiment_df["sentiment_neutral"] = (1.0 - sentiment_df["weighted_sentiment"].abs()).clip(lower=0.0)
    sentiment_df["sentiment_compound"] = sentiment_df["weighted_sentiment"]
    sentiment_df["sentiment_relevance"] = sentiment_df["relevance_score"]
    sentiment_df["sentiment_strength"] = sentiment_df["weighted_sentiment"]
    sentiment_df["sentiment_signal"] = sentiment_df["weighted_sentiment"].apply(_signal_from_weighted_sentiment)
    sentiment_df["sentiment_available"] = True

    sentiment_window = (
        sentiment_df.groupby(["symbol", "time_rounded"], as_index=False)
        .agg(
            {
                "sentiment_positive": "mean",
                "sentiment_negative": "mean",
                "sentiment_neutral": "mean",
                "sentiment_compound": "mean",
                "sentiment_count": "sum",
                "relevance_score": "mean",
                "weighted_sentiment": "mean",
                "sentiment_relevance": "mean",
                "sentiment_strength": "mean",
                "sentiment_available": "max",
            }
        )
        .sort_values("time_rounded")
    )
    sentiment_window["sentiment_signal"] = sentiment_window["weighted_sentiment"].apply(_signal_from_weighted_sentiment)

    aligned_parts = []
    base_frame = pd.DataFrame({"time_rounded": round_time_index(base_index)})
    base_frame["time_rounded"] = pd.to_datetime(base_frame["time_rounded"], utc=True).dt.round("1s").astype("datetime64[ns, UTC]")
    base_frame["symbol"] = symbol
    sentiment_window["time_rounded"] = pd.to_datetime(sentiment_window["time_rounded"], utc=True).dt.round("1s").astype("datetime64[ns, UTC]")
    
    for base_symbol, symbol_base in base_frame.groupby("symbol", sort=False):
        symbol_base = symbol_base.sort_values("time_rounded").copy()
        symbol_window = sentiment_window[sentiment_window["symbol"] == base_symbol].sort_values("time_rounded").copy()
        if symbol_window.empty:
            symbol_base["sentiment_positive"] = 0.0
            symbol_base["sentiment_negative"] = 0.0
            symbol_base["sentiment_neutral"] = 0.0
            symbol_base["sentiment_compound"] = 0.0
            symbol_base["sentiment_count"] = 0.0
            symbol_base["relevance_score"] = 0.0
            symbol_base["weighted_sentiment"] = 0.0
            symbol_base["sentiment_relevance"] = 0.0
            symbol_base["sentiment_strength"] = 0.0
            symbol_base["sentiment_signal"] = "UNAVAILABLE"
            symbol_base["sentiment_available"] = False
            aligned_parts.append(symbol_base)
            continue

        aligned_parts.append(
            pd.merge_asof(
                symbol_base,
                symbol_window.drop(columns=["symbol"]),
                on="time_rounded",
                direction="backward",
            )
        )

    aligned = pd.concat(aligned_parts, axis=0, ignore_index=True).fillna(
        {
            "sentiment_positive": 0.0,
            "sentiment_negative": 0.0,
            "sentiment_neutral": 0.0,
            "sentiment_compound": 0.0,
            "sentiment_count": 0.0,
            "relevance_score": 0.0,
            "weighted_sentiment": 0.0,
            "sentiment_relevance": 0.0,
            "sentiment_strength": 0.0,
            "sentiment_available": False,
        }
    )
    aligned["sentiment_signal"] = aligned["weighted_sentiment"].apply(_signal_from_weighted_sentiment)
    if not live_status["available"]:
        aligned["sentiment_available"] = False
        aligned.loc[aligned["sentiment_signal"].eq("HOLD"), "sentiment_signal"] = "UNAVAILABLE"
    return aligned


def _recent_smoothed_sentiment_snapshot(symbol: str) -> Dict[str, float] | None:
    db = SessionLocal()
    try:
        rows = (
            db.query(NewsSentiment)
            .filter(NewsSentiment.symbol == symbol)
            .order_by(NewsSentiment.published_at.desc())
            .limit(ROLLING_WINDOWS)
            .all()
        )
    finally:
        db.close()

    if not rows:
        return None

    recent = pd.DataFrame(
        [
            {
                "sentiment_score": float(row.sentiment_score or 0.0),
                "relevance_score": float(row.relevance_score or 0.0),
                "article_count": float(row.article_count or 1.0),
            }
            for row in reversed(rows)
        ]
    )
    recent["sentiment_score"] = recent["sentiment_score"].rolling(ROLLING_WINDOWS, min_periods=1).mean()
    
    base_score = recent["sentiment_score"]
    raw_multiplier = (recent["relevance_score"] + 0.5) * np.log1p(recent["article_count"].clip(lower=1.0))
    attenuation = (base_score.abs() / 0.05).clip(upper=1.0)
    effective_multiplier = 1.0 + (raw_multiplier - 1.0) * attenuation
    weighted_score = (base_score * effective_multiplier).iloc[-1]
    
    return {
        "score": float(recent["sentiment_score"].iloc[-1]),
        "weighted_score": float(weighted_score),
        "article_count": int(recent["article_count"].sum()),
    }

def get_live_sentiment_snapshot(symbol: str, mode="LIVE") -> Dict[str, object]:
    status = fetch_and_store_news(symbol)
    if not status["available"]:
        return {
            "available": False,
            "score": None,
            "weighted_score": None,
            "signal": "UNAVAILABLE",
            "label": "UNAVAILABLE",
            "source": status["source"],
            "article_count": 0,
            "reason": status["reason"],
        }

    score = float(status["score"])
    weighted_score = float(status["weighted_score"])
    article_count = int(status["article_count"])

    if mode != "LIVE":
        smoothed = _recent_smoothed_sentiment_snapshot(symbol)
        if smoothed is not None:
            score = float(smoothed["score"])
            weighted_score = float(smoothed["weighted_score"])
            article_count = max(article_count, int(smoothed["article_count"]))

    return {
        "available": True,
        "score": score,
        "weighted_score": weighted_score,
        "signal": _signal_from_weighted_sentiment(weighted_score),
        "label": _label_from_weighted_sentiment(weighted_score),
        "source": status["source"],
        "article_count": article_count,
        "stock_article_count": status["stock_article_count"],
        "market_article_count": status["market_article_count"],
        "reason": "ok",
    }
