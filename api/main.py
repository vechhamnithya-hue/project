import logging
import os
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import BackgroundTasks, FastAPI

from core.database import init_db, get_db
from core.evaluator import get_current_accuracy
from core.models import Prediction
from sqlalchemy.orm import Session
from fastapi import Depends

IST = ZoneInfo("Asia/Kolkata")
N8N_WEBHOOK_URL = "http://localhost:5678/webhook/stock-alert"
ENABLE_WEBHOOKS = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Stock Analysis System",
    description="Weighted multi-model stock prediction API",
    version="5.0",
)

os.makedirs("reports", exist_ok=True)

from pydantic import BaseModel
from api.analysis_engine import run_analysis, start_scheduler
from models.train_model import retrain_models

class PipelineRequest(BaseModel):
    mode: str = "LIVE"

@app.on_event("startup")
async def startup_event():
    logger.info("Initializing database...")
    init_db()
    logger.info("Database initialized successfully.")
    start_scheduler()

@app.post("/run-full-pipeline")
def analyze(request: PipelineRequest, background_tasks: BackgroundTasks = None):
    mode = request.mode.upper()
    if mode == "BACKTEST":
        return retrain_models()
    return run_analysis(mode=mode, background_tasks=background_tasks)

@app.get("/get-predictions/{ticker}")
def get_predictions(ticker: str, db: Session = Depends(get_db)):
    from core.models import LivePrediction
    # Fetch recent predictions for the given ticker
    predictions = db.query(LivePrediction).filter(LivePrediction.symbol == ticker).order_by(LivePrediction.prediction_time.desc()).limit(1).all()
    if not predictions:
        return {"status": "error", "message": f"No predictions found for {ticker}"}
    p = predictions[0]
    return {
        "status": "success",
        "ticker": p.symbol,
        "final_prediction": p.final_prediction,
        "confidence": p.confidence,
        "prediction_time": p.prediction_time.isoformat() if p.prediction_time else None
    }

@app.get("/")
def root():
    return {
        "message": "AI Stock Analysis API is running",
        "time": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
    }


@app.get("/accuracy", include_in_schema=False)
def accuracy():
    return get_current_accuracy()
