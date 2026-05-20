import logging
import math
import asyncio
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import requests

from fastapi import BackgroundTasks

from core.config_stocks import STOCKS
from features.data_agent import fetch_and_store
from core.database import save_prediction, fetch_market_data
from models.decision_engine import run_decision
from core.evaluator import evaluate_predictions
from core.email_sender import send_stock_email

IST = ZoneInfo("Asia/Kolkata")
N8N_WEBHOOK_URL = "http://localhost:5678/webhook/stock-alert"
ENABLE_WEBHOOKS = False

logger = logging.getLogger(__name__)

def clean_json(data):
    import numpy as np
    if isinstance(data, np.generic):
        return data.item()
    if isinstance(data, dict):
        return {k: clean_json(v) for k, v in data.items()}
    if isinstance(data, list):
        return [clean_json(v) for v in data]
    if isinstance(data, float):
        if math.isnan(data) or math.isinf(data):
            return 0.0
        return round(data, 6)
    if isinstance(data, datetime):
        return data.isoformat()
    return data

def update_market_data():
    import pandas as pd
    for _, symbols in STOCKS.items():
        for symbol in symbols:
            try:
                # Check DB for history
                existing_data = fetch_market_data(symbol, limit=1)
                if existing_data.empty:
                    period = "455d"
                    logger.info("No prior data found for %s. Fetching full history...", symbol)
                else:
                    period = "5d"
                    
                fetch_and_store(symbol, period=period, interval="1h")
                logger.info("Updated market data for %s (period=%s)", symbol, period)
            except Exception as exc:
                logger.warning("Skipping %s during market update: %s", symbol, exc)

def run_analysis(mode="LIVE", background_tasks: BackgroundTasks = None):
    import time
    start_time = time.time()
    
    assert mode == "LIVE", "run_analysis is exclusively for LIVE mode."

    try:
        predictions = run_decision(STOCKS, mode=mode)
    except Exception as exc:
        logger.exception("Decision engine failed: %s", exc)
        return {"status": "failed", "error": str(exc)}

    if not predictions:
        logger.warning("No predictions generated.")
        return {"status": "failed", "message": "No predictions generated."}

    logger.info("Predictions generated: %d", len(predictions))

    for stock in predictions:
        logger.info(
            "Decision output for %s | tech=%s sentiment=%s ensemble=%s overall=%s",
            stock["symbol"],
            stock["technical_prediction"],
            stock["sentiment_prediction"],
            stock["ensemble_prediction"],
            stock["final_prediction"],
        )
        prediction_time = stock["prediction_time"]
        save_prediction(
            symbol=stock["symbol"],
            prediction_time=prediction_time,
            time_rounded=stock["time_rounded"],
            target_time=stock.get("target_time") or (prediction_time + timedelta(hours=1)),
            horizon_minutes=stock.get("horizon_minutes", 60),
            entry_price=float(stock["entry_price"]),
            technical_predicted_return=stock["technical_predicted_return"],
            sentiment_predicted_return=stock["sentiment_predicted_return"],
            ensemble_predicted_return=stock["ensemble_predicted_return"],
            overall_predicted_return=stock["overall_predicted_return"],
            technical_score=stock["technical_score"],
            sentiment_score=stock["sentiment_score"],
            ensemble_score=stock["ensemble_score"],
            overall_score=stock["overall_score"],
            technical_prediction=stock["technical_prediction"],
            sentiment_prediction=stock["sentiment_prediction"],
            ensemble_prediction=stock["ensemble_prediction"],
            final_prediction=stock["final_prediction"],
            confidence=stock["confidence"],
            signal_strength=stock["signal_strength"],
            reasons=stock["reasons"],
            metadata_json=stock.get("metadata_json"),
        )

        if ENABLE_WEBHOOKS:
            try:
                requests.post(N8N_WEBHOOK_URL, json=clean_json(stock), timeout=5)
            except Exception as exc:
                logger.warning("Webhook failed for %s: %s", stock["symbol"], exc)
        
        
        try:
            print("Sending email for:", stock["symbol"])
            send_stock_email(stock)
        except Exception as exc:
            logger.error("Email failed for %s: %s", stock["symbol"], exc)

    buy_cnt = sum(1 for s in predictions if s["final_prediction"] == "BUY")
    sell_cnt = sum(1 for s in predictions if s["final_prediction"] == "SELL")
    hold_cnt = sum(1 for s in predictions if s["final_prediction"] == "HOLD")
    logger.info("Signal Distribution for this run -> BUY: %d, SELL: %d, HOLD: %d", buy_cnt, sell_cnt, hold_cnt)

    accuracy_report = evaluate_predictions()
    
    elapsed_time = time.time() - start_time
    logger.info("Analysis suite completed in %.2f seconds.", elapsed_time)
    
    return {
        "status": "completed",
        "generated_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "results": clean_json(predictions),
        "accuracy_report": accuracy_report,
        "execution_time_seconds": round(elapsed_time, 2),
    }

async def scheduled_pipeline():
    while True:
        try:
            logger.info("Starting scheduled analysis pipeline (Run every 5 min)")
            await asyncio.to_thread(run_analysis)
            logger.info("Scheduled analysis pipeline completed successfully.")
        except Exception as exc:
            logger.error("Error in scheduled pipeline: %s", exc)
        await asyncio.sleep(300)

def start_scheduler():
    logger.info("Starting background scheduler loop...")
    asyncio.create_task(scheduled_pipeline())
