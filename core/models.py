from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Column, DateTime, Float, Index, Integer, String

from core import database


def utc_now():
    return datetime.now(timezone.utc)


class StockPrice(database.Base):
    __tablename__ = "stock_prices"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    time_rounded = Column(DateTime(timezone=True), nullable=False, index=True)
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    __table_args__ = (
        Index("idx_stock_prices_symbol_timestamp", "symbol", "timestamp"),
        Index("idx_stock_prices_symbol_time_rounded", "symbol", "time_rounded"),
    )


class TechnicalIndicator(database.Base):
    __tablename__ = "technical_indicators"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    time_rounded = Column(DateTime(timezone=True), nullable=False, index=True)
    rsi = Column(Float, nullable=True)
    macd = Column(Float, nullable=True)
    macd_signal = Column(Float, nullable=True)
    bb_upper = Column(Float, nullable=True)
    bb_lower = Column(Float, nullable=True)
    bb_width = Column(Float, nullable=True)
    sma_20 = Column(Float, nullable=True)
    sma_50 = Column(Float, nullable=True)
    ema_20 = Column(Float, nullable=True)
    ema_50 = Column(Float, nullable=True)
    obv = Column(Float, nullable=True)
    atr = Column(Float, nullable=True)
    volume_ratio = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    __table_args__ = (
        Index("idx_technical_indicators_symbol_timestamp", "symbol", "timestamp"),
        Index("idx_technical_indicators_symbol_time_rounded", "symbol", "time_rounded"),
    )


class NewsSentiment(database.Base):
    __tablename__ = "news_sentiment"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=True, index=True)
    score = Column(Float, nullable=True)
    label = Column(String, nullable=True)
    article_count = Column(Integer, nullable=True)
    headline = Column(String, nullable=False)
    summary = Column(String, nullable=True)
    sentiment_score = Column(Float, nullable=False)
    relevance_score = Column(Float, nullable=True)
    sentiment_label = Column(String, nullable=True)
    published_at = Column(DateTime(timezone=True), nullable=False, index=True)
    timestamp_rounded = Column(DateTime(timezone=True), nullable=False, index=True)
    source = Column(String, nullable=True)
    raw_payload = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    __table_args__ = (
        Index("idx_news_sentiment_symbol_published", "symbol", "published_at"),
        Index("idx_news_sentiment_symbol_rounded", "symbol", "timestamp_rounded"),
    )


class LivePrediction(database.Base):
    __tablename__ = "live_predictions"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, nullable=False, index=True)
    prediction_time = Column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)
    time_rounded = Column(DateTime(timezone=True), nullable=False, index=True)
    target_time = Column(DateTime(timezone=True), nullable=True, index=True)
    horizon_minutes = Column(Integer, nullable=False, default=60)

    entry_price = Column(Float, nullable=False)
    actual_price = Column(Float, nullable=True)

    technical_predicted_return = Column(Float, nullable=True)
    sentiment_predicted_return = Column(Float, nullable=True)
    ensemble_predicted_return = Column(Float, nullable=True)
    overall_predicted_return = Column(Float, nullable=True)
    actual_return = Column(Float, nullable=True)

    technical_score = Column(Float, nullable=True)
    sentiment_score = Column(Float, nullable=True)
    ensemble_score = Column(Float, nullable=True)
    overall_score = Column(Float, nullable=True)

    technical_prediction = Column(String, nullable=True)
    sentiment_prediction = Column(String, nullable=True)
    ensemble_prediction = Column(String, nullable=True)
    final_prediction = Column(String, nullable=False)

    confidence = Column(Float, nullable=True)
    signal_strength = Column(String, nullable=True)
    reasons = Column(JSON, nullable=True)
    metadata_json = Column(JSON, nullable=True)

    evaluated = Column(Boolean, default=False, nullable=False, index=True)
    technical_correct = Column(Boolean, nullable=True)
    sentiment_correct = Column(Boolean, nullable=True)
    ensemble_correct = Column(Boolean, nullable=True)
    overall_correct = Column(Boolean, nullable=True)

    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    __table_args__ = (
        Index("idx_live_predictions_symbol_prediction_time", "symbol", "prediction_time"),
        Index("idx_live_predictions_symbol_target_time", "symbol", "target_time"),
    )


class ModelAccuracy(database.Base):
    __tablename__ = "model_accuracy"

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String, nullable=False, index=True)
    evaluated_from = Column(DateTime(timezone=True), nullable=True)
    evaluated_to = Column(DateTime(timezone=True), nullable=True)
    evaluated_predictions = Column(Integer, nullable=False, default=0)
    correct_predictions = Column(Integer, nullable=False, default=0)
    directional_accuracy = Column(Float, nullable=False, default=0.0)
    mae = Column(Float, nullable=True)
    rmse = Column(Float, nullable=True)
    metadata_json = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)


class BacktestPrediction(database.Base):
    __tablename__ = "backtest_predictions"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, nullable=False, index=True)
    prediction_time = Column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)
    time_rounded = Column(DateTime(timezone=True), nullable=False, index=True)
    target_time = Column(DateTime(timezone=True), nullable=True, index=True)
    horizon_minutes = Column(Integer, nullable=False, default=60)

    entry_price = Column(Float, nullable=False)
    actual_price = Column(Float, nullable=True)
    
    # Technical Indicators injected
    rsi = Column(Float, nullable=True)
    macd = Column(Float, nullable=True)
    sma_20 = Column(Float, nullable=True)
    sma_50 = Column(Float, nullable=True)
    ema_20 = Column(Float, nullable=True)
    ema_50 = Column(Float, nullable=True)
    atr = Column(Float, nullable=True)

    technical_predicted_return = Column(Float, nullable=True)
    sentiment_predicted_return = Column(Float, nullable=True)
    ensemble_predicted_return = Column(Float, nullable=True)
    overall_predicted_return = Column(Float, nullable=True)
    actual_return = Column(Float, nullable=True)

    technical_score = Column(Float, nullable=True)
    sentiment_score = Column(Float, nullable=True)
    ensemble_score = Column(Float, nullable=True)
    overall_score = Column(Float, nullable=True)

    technical_prediction = Column(String, nullable=True)
    sentiment_prediction = Column(String, nullable=True)
    ensemble_prediction = Column(String, nullable=True)
    final_prediction = Column(String, nullable=False)

    confidence = Column(Float, nullable=True)
    signal_strength = Column(String, nullable=True)
    reasons = Column(JSON, nullable=True)
    metadata_json = Column(JSON, nullable=True)

    evaluated = Column(Boolean, default=False, nullable=False, index=True)
    technical_correct = Column(Boolean, nullable=True)
    sentiment_correct = Column(Boolean, nullable=True)
    ensemble_correct = Column(Boolean, nullable=True)
    overall_correct = Column(Boolean, nullable=True)

    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    __table_args__ = (
        Index("idx_backtest_predictions_symbol_prediction_time", "symbol", "prediction_time"),
        Index("idx_backtest_predictions_symbol_target_time", "symbol", "target_time"),
    )


# Backward-compatible aliases used elsewhere in the repo.
MarketData = StockPrice
PredictionLog = LivePrediction
Prediction = LivePrediction
