import logging
import os
from contextlib import contextmanager

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker
import psycopg2.extras
import json

load_dotenv()

logger = logging.getLogger(__name__)

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_NAME = os.getenv("DB_NAME")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
Base = declarative_base()


def init_db():
    import models  # noqa: F401

    try:
        _safe_sql("ALTER TABLE IF EXISTS predictions RENAME TO live_predictions")
        _safe_sql("ALTER INDEX IF EXISTS idx_predictions_symbol_prediction_time RENAME TO idx_live_predictions_symbol_prediction_time")
        _safe_sql("ALTER INDEX IF EXISTS idx_predictions_symbol_target_time RENAME TO idx_live_predictions_symbol_target_time")
    except Exception as exc:
        logger.debug("Rename before create_all failed: %s", exc)

    Base.metadata.create_all(bind=engine)
    _run_migrations()


def _safe_sql(statement: str) -> None:
    with engine.begin() as conn:
        conn.execute(text(statement))


def _run_migrations():
    migrations = [
        "ALTER TABLE stock_prices ADD COLUMN IF NOT EXISTS time_rounded TIMESTAMPTZ",
        "ALTER TABLE stock_prices ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT NOW()",
        "UPDATE stock_prices SET time_rounded = date_trunc('minute', timestamp) - ((EXTRACT(MINUTE FROM timestamp)::int % 5) * INTERVAL '1 minute') WHERE time_rounded IS NULL",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS time_rounded TIMESTAMPTZ",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT NOW()",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS bb_upper DOUBLE PRECISION",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS bb_lower DOUBLE PRECISION",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS bb_width DOUBLE PRECISION",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS sma_20 DOUBLE PRECISION",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS sma_50 DOUBLE PRECISION",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS ema_20 DOUBLE PRECISION",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS ema_50 DOUBLE PRECISION",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS obv DOUBLE PRECISION",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS atr DOUBLE PRECISION",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS volume_ratio DOUBLE PRECISION",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS return_1d DOUBLE PRECISION",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS return_3d DOUBLE PRECISION",
        "ALTER TABLE technical_indicators ADD COLUMN IF NOT EXISTS rsi_slope DOUBLE PRECISION",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS sentiment_label VARCHAR",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS headline VARCHAR",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS summary TEXT",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS timestamp TIMESTAMPTZ",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS score DOUBLE PRECISION",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS label VARCHAR",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS article_count INTEGER DEFAULT 0",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS published_at TIMESTAMPTZ",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS sentiment_score DOUBLE PRECISION",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS relevance_score DOUBLE PRECISION",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS timestamp_rounded TIMESTAMPTZ",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS source VARCHAR",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS raw_payload JSON",
        "ALTER TABLE news_sentiment ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT NOW()",
        "ALTER TABLE IF EXISTS predictions RENAME TO live_predictions",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS time_rounded TIMESTAMPTZ",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS target_time TIMESTAMPTZ",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS horizon_minutes INTEGER DEFAULT 60",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS actual_price DOUBLE PRECISION",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS technical_predicted_return DOUBLE PRECISION",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS sentiment_predicted_return DOUBLE PRECISION",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS ensemble_predicted_return DOUBLE PRECISION",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS overall_predicted_return DOUBLE PRECISION",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS actual_return DOUBLE PRECISION",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS technical_score DOUBLE PRECISION",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS sentiment_score DOUBLE PRECISION",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS ensemble_score DOUBLE PRECISION",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS overall_score DOUBLE PRECISION",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS technical_prediction VARCHAR",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS sentiment_prediction VARCHAR",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS ensemble_prediction VARCHAR",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS final_prediction VARCHAR",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS confidence DOUBLE PRECISION",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS signal_strength VARCHAR",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS reasons JSON",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS metadata_json JSON",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS evaluated BOOLEAN DEFAULT FALSE",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS technical_correct BOOLEAN",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS sentiment_correct BOOLEAN",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS ensemble_correct BOOLEAN",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS overall_correct BOOLEAN",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT NOW()",
        "ALTER TABLE live_predictions ADD COLUMN IF NOT EXISTS prediction_time TIMESTAMPTZ DEFAULT NOW()",
        "ALTER TABLE model_accuracy ADD COLUMN IF NOT EXISTS model_name VARCHAR",
        "ALTER TABLE model_accuracy ADD COLUMN IF NOT EXISTS metadata_json JSON",
        "ALTER TABLE model_accuracy ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT NOW()",
        "ALTER TABLE model_accuracy ADD COLUMN IF NOT EXISTS evaluated_from TIMESTAMPTZ",
        "ALTER TABLE model_accuracy ADD COLUMN IF NOT EXISTS evaluated_to TIMESTAMPTZ",
        "ALTER TABLE model_accuracy ADD COLUMN IF NOT EXISTS evaluated_predictions INTEGER DEFAULT 0",
        "ALTER TABLE model_accuracy ADD COLUMN IF NOT EXISTS correct_predictions INTEGER DEFAULT 0",
        "ALTER TABLE model_accuracy ADD COLUMN IF NOT EXISTS directional_accuracy DOUBLE PRECISION DEFAULT 0",
        "ALTER TABLE model_accuracy ADD COLUMN IF NOT EXISTS mae DOUBLE PRECISION",
        "ALTER TABLE model_accuracy ADD COLUMN IF NOT EXISTS rmse DOUBLE PRECISION",
    ]
    for statement in migrations:
        try:
            _safe_sql(statement)
        except Exception as exc:
            logger.debug("Migration skipped for statement %s because %s", statement, exc)


@contextmanager
def session_scope():
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _floor_5min(timestamp):
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.floor("5min").to_pydatetime()


def insert_market_data(rows):
    from core.models import StockPrice

    if not rows:
        return 0

    inserted = 0
    with session_scope() as db:
        for row in rows:
            timestamp, symbol, open_p, high_p, low_p, close_p, volume = row
            ts = pd.Timestamp(timestamp)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")

            exists = (
                db.query(StockPrice)
                .filter(StockPrice.symbol == symbol, StockPrice.timestamp == ts.to_pydatetime())
                .first()
            )
            if exists:
                exists.open = float(open_p)
                exists.high = float(high_p)
                exists.low = float(low_p)
                exists.close = float(close_p)
                exists.volume = float(volume)
                exists.time_rounded = _floor_5min(ts)
            else:
                db.add(
                    StockPrice(
                        symbol=symbol,
                        timestamp=ts.to_pydatetime(),
                        time_rounded=_floor_5min(ts),
                        open=float(open_p),
                        high=float(high_p),
                        low=float(low_p),
                        close=float(close_p),
                        volume=float(volume),
                    )
                )
            inserted += 1

    logger.info("Stored %s stock price rows.", inserted)
    return inserted


def save_technical_indicators(records):
    from core.models import TechnicalIndicator

    if not records:
        return 0

    inserted = 0
    with session_scope() as db:
        for record in records:
            timestamp = pd.Timestamp(record["timestamp"])
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize("UTC")
            else:
                timestamp = timestamp.tz_convert("UTC")

            existing = (
                db.query(TechnicalIndicator)
                .filter(
                    TechnicalIndicator.symbol == record["symbol"],
                    TechnicalIndicator.timestamp == timestamp.to_pydatetime(),
                )
                .first()
            )
            target = existing or TechnicalIndicator(
                symbol=record["symbol"],
                timestamp=timestamp.to_pydatetime(),
                time_rounded=_floor_5min(record["time_rounded"]),
            )

            for field in (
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
            ):
                setattr(target, field, None if pd.isna(record.get(field)) else float(record.get(field)))

            if not existing:
                db.add(target)
            inserted += 1

    logger.info("Stored %s technical indicator rows.", inserted)
    return inserted


def save_news_sentiment(records):
    from core.models import NewsSentiment

    if not records:
        return 0

    inserted = 0
    try:
        with session_scope() as db:
            for record in records:
                published_at = pd.Timestamp(record["published_at"])
                if published_at.tzinfo is None:
                    published_at = published_at.tz_localize("UTC")
                else:
                    published_at = published_at.tz_convert("UTC")

                existing = (
                    db.query(NewsSentiment)
                    .filter(
                        NewsSentiment.symbol == record["symbol"],
                        NewsSentiment.headline == record["headline"],
                        NewsSentiment.published_at == published_at.to_pydatetime(),
                    )
                    .first()
                )
                if existing:
                    continue

                db.add(
                    NewsSentiment(
                        symbol=record["symbol"],
                        timestamp=published_at.to_pydatetime(),
                        score=float(record["sentiment_score"]),
                        label=record.get("sentiment_label"),
                        article_count=1,
                        headline=record["headline"],
                        summary=record.get("summary"),
                        sentiment_score=float(record["sentiment_score"]),
                        relevance_score=float(record.get("relevance_score", 0.0)),
                        sentiment_label=record.get("sentiment_label"),
                        published_at=published_at.to_pydatetime(),
                        timestamp_rounded=_floor_5min(record["timestamp_rounded"]),
                        source=record.get("source"),
                        raw_payload=record.get("raw_payload"),
                    )
                )
                inserted += 1
    except Exception as exc:
        logger.warning("Skipping sentiment persistence because insert failed: %s", exc)
        return 0

    logger.info("Stored %s sentiment rows.", inserted)
    return inserted


def to_native(val):
    import numpy as np
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, dict):
        return {k: to_native(v) for k, v in val.items()}
    if isinstance(val, list):
        return [to_native(v) for v in val]
    return val


def save_prediction(**payload):
    from core.models import LivePrediction
    
    payload = {k: to_native(v) for k, v in payload.items()}

    with session_scope() as db:
        logger.info(
            "Saving prediction %s | tech=%s sentiment=%s ensemble=%s overall=%s",
            payload.get("symbol"),
            payload.get("technical_prediction"),
            payload.get("sentiment_prediction"),
            payload.get("ensemble_prediction"),
            payload.get("final_prediction"),
        )
        prediction = LivePrediction(**payload)
        db.add(prediction)
        db.flush()
        db.refresh(prediction)
        logger.info(
            "Stored prediction id=%s for %s at %s",
            prediction.id,
            prediction.symbol,
            prediction.prediction_time,
        )
        return prediction.id


def save_backtest_predictions_batch(payloads: list[dict]):
    if not payloads:
        return 0
        
    keys = list(payloads[0].keys())
    columns = ", ".join(keys)
    
    insert_query = f"INSERT INTO backtest_predictions ({columns}) VALUES %s"
    
    def process_val(val):
        if isinstance(val, dict):
            return json.dumps(val)
        if hasattr(val, "to_pydatetime"):
            return val.to_pydatetime()
        # handle numpy types
        return to_native(val)
        
    data = [tuple(process_val(p.get(k)) for k in keys) for p in payloads]
    
    with engine.raw_connection() as raw_conn:
        with raw_conn.cursor() as cur:
            psycopg2.extras.execute_values(cur, insert_query, data)
        raw_conn.commit()
            
    return len(payloads)


def save_model_accuracy(metrics):
    from core.models import ModelAccuracy

    stored = 0
    with session_scope() as db:
        for model_name, block in metrics.items():
            if model_name == "overall_system":
                stored_name = model_name
            else:
                stored_name = model_name

            db.add(
                ModelAccuracy(
                    model_name=stored_name,
                    evaluated_from=block.get("evaluated_from"),
                    evaluated_to=block.get("evaluated_to"),
                    evaluated_predictions=int(block.get("evaluated_predictions", 0)),
                    correct_predictions=int(block.get("correct_predictions", 0)),
                    directional_accuracy=float(block.get("accuracy_percent", 0.0)),
                    mae=block.get("mae"),
                    rmse=block.get("rmse"),
                    metadata_json=block.get("metadata"),
                )
            )
            stored += 1

    logger.info("Stored %s model accuracy snapshots.", stored)
    return stored


def fetch_market_data(symbol: str, limit: int | None = 3000) -> pd.DataFrame:
    from core.models import StockPrice

    with session_scope() as db:
        query = f"SELECT timestamp, open as \"Open\", high as \"High\", low as \"Low\", close as \"Close\", volume as \"Volume\" FROM stock_prices WHERE symbol = '{symbol}' ORDER BY timestamp ASC"
        try:
            df = pd.read_sql(query, db.bind)
        except Exception:
            df = pd.DataFrame()

    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").sort_index()
        if limit is not None and len(df) > limit:
            df = df.tail(limit)
        return df

    df = yf.download(symbol, period="730d", interval="1h", auto_adjust=False, progress=False, threads=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    rows_to_store = []
    for timestamp, row in df.iterrows():
        ts = pd.Timestamp(timestamp)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        rows_to_store.append(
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
    insert_market_data(rows_to_store)
    if limit is not None:
        return df.tail(limit)
    return df
