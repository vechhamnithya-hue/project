import logging
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from sqlalchemy.orm import Session

from core.database import SessionLocal, save_model_accuracy
from core.models import Prediction
from features.price_service import get_current_price, get_price_at_or_after
from models.training_dataset import MIN_THRESHOLD_FLOOR, adaptive_label_threshold

logger = logging.getLogger(__name__)

HIGH_CONFIDENCE_THRESHOLD = 0.15
RECENT_PERFORMANCE_WINDOW = 100
RECENT_WEIGHT_BLEND = 0.30
BEST_MODEL_RECENT_BONUS = 1.08
SENTIMENT_UNDERPERFORMANCE_CUTOFF = 55.0
SENTIMENT_WEIGHT_PENALTY = 0.65
COMPONENT_LOW_CONFIDENCE_HOLD = 0.05
DEFAULT_COMPONENT_WEIGHTS = {
    "technical": 0.20,
    "extra_trees": 0.15,
    "lightgbm": 0.25,
    "xgboost": 0.40,
}
DEFAULT_DECISION_WEIGHTS = {
    "technical": 0.35,
    "sentiment": 0.25,
    "ensemble": 0.40,
}


def _empty_metric_block() -> dict:
    return {
        "overall_accuracy": 0.0,
        "accuracy_percent": 0.0,
        "evaluated_predictions": 0,
        "correct_predictions": 0,
        "high_conf_accuracy": 0.0,
        "high_conf_accuracy_percent": 0.0,
        "high_conf_evaluated_predictions": 0,
        "high_conf_correct_predictions": 0,
        "coverage": 0.0,
        "coverage_percent": 0.0,
        "hold_predictions": 0,
        "hold_ratio": 0.0,
        "hold_ratio_percent": 0.0,
        "recent_accuracy": 0.0,
        "recent_accuracy_percent": 0.0,
        "recent_evaluated_predictions": 0,
        "recent_correct_predictions": 0,
        "weighted_accuracy": 0.0,
        "precision_percent": 0.0,
        "recall_percent": 0.0,
        "f1_percent": 0.0,
        "sharpe_like": 0.0,
        "evaluated_from": None,
        "evaluated_to": None,
        "precision_mode": {
            "high_conf_accuracy": 0.0,
            "coverage": 0.0,
            "threshold": HIGH_CONFIDENCE_THRESHOLD,
            "evaluated_predictions": 0,
            "correct_predictions": 0,
        },
        "metadata": {
            "hold_predictions": 0,
            "hold_ratio_percent": 0.0,
            "recent_accuracy_percent": 0.0,
            "recent_evaluated_predictions": 0,
            "weighted_accuracy": 0.0,
            "precision_percent": 0.0,
            "recall_percent": 0.0,
            "f1_percent": 0.0,
            "sharpe_like": 0.0,
        },
    }


def _metadata(row: Prediction) -> dict:
    return row.metadata_json if isinstance(row.metadata_json, dict) else {}


def _evaluation_threshold(row: Prediction) -> float:
    metadata = _metadata(row)
    stored_threshold = metadata.get("adaptive_threshold")
    if stored_threshold is not None:
        try:
            return max(float(stored_threshold), MIN_THRESHOLD_FLOOR)
        except (TypeError, ValueError):
            pass

    atr_ratio = metadata.get("atr_ratio")
    trend_strength = metadata.get("trend_strength", 0.0)
    if atr_ratio is not None:
        return adaptive_label_threshold(atr_ratio, trend_strength)
    return MIN_THRESHOLD_FLOOR


def _actual_label(actual_return: float, row: Prediction) -> str:
    threshold = _evaluation_threshold(row)
    if actual_return > threshold:
        return "BUY"
    if actual_return < -threshold:
        return "SELL"
    return "HOLD"


def _evaluate_label(predicted_label: str | None, actual_label: str) -> bool | None:
    if predicted_label not in {"BUY", "SELL"}:
        return None
    if actual_label == "HOLD":
        return None
    return predicted_label == actual_label


def _confidence_value(row: Prediction, prediction_column: str) -> float | None:
    if prediction_column == "technical_prediction":
        score = row.technical_score
    elif prediction_column == "sentiment_prediction":
        score = row.sentiment_score
    elif prediction_column == "ensemble_prediction":
        score = row.ensemble_score
    else:
        score = row.confidence

    if score is None:
        return None
    if prediction_column == "final_prediction":
        return float(score)
    return abs(float(score) - 0.5)


def _prediction_rows(db: Session, prediction_column: str, return_column: str):
    return (
        db.query(Prediction)
        .filter(
            Prediction.evaluated.is_(True),
            Prediction.actual_return.isnot(None),
            getattr(Prediction, return_column).isnot(None),
            getattr(Prediction, prediction_column).isnot(None),
        )
        .order_by(Prediction.prediction_time.asc())
        .all()
    )


def _finalize_metric(records: list[dict], evaluated_from, evaluated_to) -> dict:
    actionable = [record for record in records if record["prediction"] in {"BUY", "SELL"} and record["correct"] is not None]
    evaluated = len(actionable)
    correct = sum(1 for record in actionable if record["correct"])
    accuracy = round((correct / evaluated) * 100, 2) if evaluated else 0.0
    if evaluated:
        precision, recall, f1, _ = precision_recall_fscore_support(
            np.array([1 if record["actual_label"] == "BUY" else 0 for record in actionable]),
            np.array([1 if record["prediction"] == "BUY" else 0 for record in actionable]),
            average="binary",
            zero_division=0,
        )
    else:
        precision = recall = f1 = 0.0

    high_conf_rows = [record for record in actionable if (record["confidence"] or 0.0) > HIGH_CONFIDENCE_THRESHOLD]
    high_conf_evaluated = len(high_conf_rows)
    high_conf_correct = sum(1 for record in high_conf_rows if record["correct"])
    high_conf_accuracy = round((high_conf_correct / high_conf_evaluated) * 100, 2) if high_conf_evaluated else 0.0
    coverage = round((high_conf_evaluated / evaluated) * 100, 2) if evaluated else 0.0

    hold_predictions = sum(1 for record in records if record["prediction"] == "HOLD")
    hold_base = len(records)
    hold_ratio = round((hold_predictions / hold_base) * 100, 2) if hold_base else 0.0

    recent_rows = actionable[-RECENT_PERFORMANCE_WINDOW:]
    recent_evaluated = len(recent_rows)
    recent_correct = sum(1 for record in recent_rows if record["correct"])
    recent_accuracy = round((recent_correct / recent_evaluated) * 100, 2) if recent_evaluated else 0.0
    weighted_accuracy = round(
        ((1.0 - RECENT_WEIGHT_BLEND) * accuracy) + (RECENT_WEIGHT_BLEND * (recent_accuracy or accuracy)),
        2,
    ) if evaluated else 0.0
    if actionable:
        strategy_returns = np.array(
            [
                (1.0 if record["prediction"] == "BUY" else -1.0) * float(record["actual_return"])
                for record in actionable
            ],
            dtype=float,
        )
        sharpe_like = round(float((strategy_returns.mean() / (strategy_returns.std() + 1e-9)) * np.sqrt(len(strategy_returns))), 4)
    else:
        sharpe_like = 0.0

    return {
        "overall_accuracy": accuracy,
        "accuracy_percent": accuracy,
        "precision_percent": round(float(precision) * 100, 2),
        "recall_percent": round(float(recall) * 100, 2),
        "f1_percent": round(float(f1) * 100, 2),
        "sharpe_like": sharpe_like,
        "evaluated_predictions": evaluated,
        "correct_predictions": correct,
        "high_conf_accuracy": high_conf_accuracy,
        "high_conf_accuracy_percent": high_conf_accuracy,
        "high_conf_evaluated_predictions": high_conf_evaluated,
        "high_conf_correct_predictions": high_conf_correct,
        "coverage": coverage,
        "coverage_percent": coverage,
        "hold_predictions": hold_predictions,
        "hold_ratio": hold_ratio,
        "hold_ratio_percent": hold_ratio,
        "recent_accuracy": recent_accuracy,
        "recent_accuracy_percent": recent_accuracy,
        "recent_evaluated_predictions": recent_evaluated,
        "recent_correct_predictions": recent_correct,
        "weighted_accuracy": weighted_accuracy,
        "evaluated_from": evaluated_from,
        "evaluated_to": evaluated_to,
        "precision_mode": {
            "high_conf_accuracy": high_conf_accuracy,
            "coverage": coverage,
            "threshold": HIGH_CONFIDENCE_THRESHOLD,
            "evaluated_predictions": high_conf_evaluated,
            "correct_predictions": high_conf_correct,
        },
        "metadata": {
            "hold_predictions": hold_predictions,
            "hold_ratio_percent": hold_ratio,
            "recent_accuracy_percent": recent_accuracy,
            "recent_evaluated_predictions": recent_evaluated,
            "weighted_accuracy": weighted_accuracy,
            "precision_percent": round(float(precision) * 100, 2),
            "recall_percent": round(float(recall) * 100, 2),
            "f1_percent": round(float(f1) * 100, 2),
            "sharpe_like": sharpe_like,
        },
    }


def _metric_block(db: Session, prediction_column: str, correct_column: str, return_column: str):
    rows = _prediction_rows(db, prediction_column, return_column)
    records = [
        {
            "prediction": getattr(row, prediction_column),
            "correct": getattr(row, correct_column),
            "confidence": _confidence_value(row, prediction_column),
            "actual_label": _actual_label(float(row.actual_return), row),
            "actual_return": float(row.actual_return),
        }
        for row in rows
    ]

    if rows:
        evaluated_from = min(row.prediction_time for row in rows)
        evaluated_to = max(row.prediction_time for row in rows)
    else:
        evaluated_from = None
        evaluated_to = None
    return _finalize_metric(records, evaluated_from, evaluated_to)

def _build_accuracy_report(db: Session) -> dict:
    return {
        "technical_model": _metric_block(db, "technical_prediction", "technical_correct", "technical_predicted_return"),
        "sentiment_model": _metric_block(db, "sentiment_prediction", "sentiment_correct", "sentiment_predicted_return"),
        "ensemble_model": _metric_block(db, "ensemble_prediction", "ensemble_correct", "ensemble_predicted_return"),
        "overall_system": _metric_block(db, "final_prediction", "overall_correct", "overall_predicted_return"),
    }


def _component_score(row: Prediction, model_name: str) -> float | None:
    metadata = _metadata(row)
    components = metadata.get("ensemble_components") if isinstance(metadata.get("ensemble_components"), dict) else {}

    if model_name == "technical":
        score = components.get("technical_selector_score", row.technical_score)
    else:
        score = components.get(f"{model_name}_score")

    if score is None:
        return None

    try:
        return float(score)
    except (TypeError, ValueError):
        return None


def _score_to_prediction(score: float | None) -> str | None:
    if score is None:
        return None
    confidence = abs(float(score) - 0.5) * 2
    if confidence < COMPONENT_LOW_CONFIDENCE_HOLD:
        return "HOLD"
    return "BUY" if float(score) >= 0.5 else "SELL"


def _component_metric(rows: list[Prediction], model_name: str) -> dict:
    records = []
    scoped_rows = []

    for row in rows:
        actual_label = _actual_label(float(row.actual_return), row)
        if actual_label == "HOLD":
            continue

        score = _component_score(row, model_name)
        prediction = _score_to_prediction(score)
        if prediction is None:
            continue

        records.append(
            {
                "prediction": prediction,
                "correct": None if prediction == "HOLD" else prediction == actual_label,
                "confidence": None if score is None else abs(float(score) - 0.5),
                "actual_label": actual_label,
                "actual_return": float(row.actual_return),
            }
        )
        scoped_rows.append(row)

    if scoped_rows:
        evaluated_from = min(row.prediction_time for row in scoped_rows)
        evaluated_to = max(row.prediction_time for row in scoped_rows)
    else:
        evaluated_from = None
        evaluated_to = None
    return _finalize_metric(records, evaluated_from, evaluated_to)


def _normalize_weights(scores: dict[str, float], fallback: dict[str, float]) -> dict[str, float]:
    cleaned = {}
    for name, fallback_value in fallback.items():
        raw_value = scores.get(name, fallback_value)
        try:
            cleaned[name] = max(float(raw_value), 0.0)
        except (TypeError, ValueError):
            cleaned[name] = fallback_value

    total = sum(cleaned.values())
    if total <= 0:
        total = sum(fallback.values())
        return {name: weight / total for name, weight in fallback.items()}
    return {name: value / total for name, value in cleaned.items()}


def _effective_weight_score(metric: dict) -> float:
    weighted_accuracy = float(metric.get("weighted_accuracy", metric.get("accuracy_percent", 0.0)) or 0.0)
    hold_ratio = float(metric.get("hold_ratio_percent", 0.0) or 0.0)
    hold_penalty = max(0.75, 1.0 - (hold_ratio / 200.0))
    return max(weighted_accuracy * hold_penalty, 0.0)


def get_live_weight_snapshot(window: int = RECENT_PERFORMANCE_WINDOW) -> dict:
    db: Session = SessionLocal()
    try:
        evaluated_rows = (
            db.query(Prediction)
            .filter(Prediction.evaluated.is_(True), Prediction.actual_return.isnot(None))
            .order_by(Prediction.prediction_time.asc())
            .all()
        )

        decision_metrics = {
            "technical": _metric_block(db, "technical_prediction", "technical_correct", "technical_predicted_return"),
            "sentiment": _metric_block(db, "sentiment_prediction", "sentiment_correct", "sentiment_predicted_return"),
            "ensemble": _metric_block(db, "ensemble_prediction", "ensemble_correct", "ensemble_predicted_return"),
        }
        component_metrics = {
            "technical": _component_metric(evaluated_rows, "technical"),
            "extra_trees": _component_metric(evaluated_rows, "extra_trees"),
            "lightgbm": _component_metric(evaluated_rows, "lightgbm"),
            "xgboost": _component_metric(evaluated_rows, "xgboost"),
        }

        component_scores = {name: _effective_weight_score(metric) for name, metric in component_metrics.items()}
        component_recent = {
            name: float(metric.get("recent_accuracy_percent", 0.0) or 0.0)
            for name, metric in component_metrics.items()
        }
        if component_recent:
            best_component = max(component_recent, key=component_recent.get)
            if component_metrics[best_component]["recent_evaluated_predictions"] >= min(window, RECENT_PERFORMANCE_WINDOW) // 4:
                component_scores[best_component] *= BEST_MODEL_RECENT_BONUS

        decision_scores = {name: _effective_weight_score(metric) for name, metric in decision_metrics.items()}
        sentiment_metric = decision_metrics["sentiment"]
        if float(sentiment_metric.get("accuracy_percent", 0.0) or 0.0) < SENTIMENT_UNDERPERFORMANCE_CUTOFF:
            decision_scores["sentiment"] *= SENTIMENT_WEIGHT_PENALTY

        decision_recent = {
            name: float(metric.get("recent_accuracy_percent", 0.0) or 0.0)
            for name, metric in decision_metrics.items()
        }
        if decision_recent:
            best_decision = max(decision_recent, key=decision_recent.get)
            if decision_metrics[best_decision]["recent_evaluated_predictions"] >= min(window, RECENT_PERFORMANCE_WINDOW) // 4:
                decision_scores[best_decision] *= BEST_MODEL_RECENT_BONUS

        return {
            "component_weights": _normalize_weights(component_scores, DEFAULT_COMPONENT_WEIGHTS),
            "decision_weights": _normalize_weights(decision_scores, DEFAULT_DECISION_WEIGHTS),
            "component_metrics": component_metrics,
            "decision_metrics": decision_metrics,
            "recent_window": window,
            "evaluated_rows": len(evaluated_rows),
        }
    finally:
        db.close()


def evaluate_predictions():
    db: Session = SessionLocal()
    try:
        now = datetime.now(timezone.utc)
        pending = (
            db.query(Prediction)
            .filter(
                Prediction.evaluated.is_(False),
                Prediction.target_time.isnot(None),
                Prediction.target_time <= now,
            )
            .all()
        )

        for prediction in pending:
            actual_price = get_price_at_or_after(prediction.symbol, prediction.target_time)
            if actual_price is None:
                actual_price = get_current_price(prediction.symbol)
            if actual_price is None or prediction.entry_price <= 0:
                continue

            actual_return = float(actual_price / prediction.entry_price - 1.0)
            actual_label = _actual_label(actual_return, prediction)

            prediction.actual_price = float(actual_price)
            prediction.actual_return = actual_return
            prediction.technical_correct = _evaluate_label(prediction.technical_prediction, actual_label)
            prediction.sentiment_correct = _evaluate_label(prediction.sentiment_prediction, actual_label)
            prediction.ensemble_correct = _evaluate_label(prediction.ensemble_prediction, actual_label)
            prediction.overall_correct = _evaluate_label(prediction.final_prediction, actual_label)
            prediction.evaluated = True
            db.add(prediction)

        db.commit()

        metrics = _build_accuracy_report(db)
        save_model_accuracy(metrics)
        return metrics
    except Exception as exc:
        logger.exception("Prediction evaluation failed: %s", exc)
        db.rollback()
        return {
            "technical_model": _empty_metric_block(),
            "sentiment_model": _empty_metric_block(),
            "ensemble_model": _empty_metric_block(),
            "overall_system": _empty_metric_block(),
        }
    finally:
        db.close()


def get_current_accuracy():
    db: Session = SessionLocal()
    try:
        report = _build_accuracy_report(db)
        filtered_report = {}
        for key, value in report.items():
            filtered_report[key] = {
                "accuracy_percent": value.get("accuracy_percent", 0.0),
                "evaluated_predictions": value.get("evaluated_predictions", 0),
                "correct_predictions": value.get("correct_predictions", 0),
                "evaluated_from": value.get("evaluated_from"),
                "evaluated_to": value.get("evaluated_to"),
            }
        return filtered_report
    finally:
        db.close()
