import logging
from datetime import timedelta
from typing import Dict, List

import numpy as np
import pandas as pd

from core.evaluator import get_live_weight_snapshot
from features.feature_pipeline import build_live_feature_row, load_pipeline_artifacts
from models.ml_predictor import predict_ensemble
from models.sentiment_engine import build_sentiment_aggregate, get_live_sentiment_snapshot
from models.training_dataset import adaptive_label_threshold
from features.indicators_helper import secondary_indicator_state, normalize_component_weights

logger = logging.getLogger(__name__)

PREDICTION_HORIZON_HOURS = 4
LOW_CONFIDENCE_THRESHOLD = 0.15
HIGH_CONFIDENCE_THRESHOLD = 0.60
BUY_THRESHOLD_DEFAULT = 0.42
SOFT_VOTE_TECHNICAL_WEIGHT = 0.80
SOFT_VOTE_SENTIMENT_WEIGHT = 0.20
ENSEMBLE_CONFIRMATION_WEIGHT = 0.25
ENSEMBLE_DISAGREEMENT_WEIGHT = 0.10
DEFAULT_COMPONENT_WEIGHTS = {
    "technical": 0.20,
    "extra_trees": 0.15,
    "lightgbm": 0.25,
    "xgboost": 0.40,
}
DEFAULT_DECISION_WEIGHTS = {
    "technical": 0.45,
    "ensemble": 0.30,
    "sentiment": 0.25,
}


def _normalize_weights(weights: dict | None, fallback: dict[str, float]) -> dict[str, float]:
    return normalize_component_weights(weights, fallback)


def _artifact_component_weights(artifacts) -> dict[str, float]:
    raw = dict(getattr(artifacts, "ensemble_weights", {}) or {})
    raw.setdefault("technical", DEFAULT_COMPONENT_WEIGHTS["technical"])
    return _normalize_weights(raw, DEFAULT_COMPONENT_WEIGHTS)


def _artifact_decision_weights(artifacts) -> dict[str, float]:
    raw = dict(getattr(artifacts, "decision_weights", {}) or {})
    return _normalize_weights(raw, DEFAULT_DECISION_WEIGHTS)


def _decision_weights(snapshot: dict | None, artifacts, sentiment_active: bool) -> dict[str, float]:
    live_weights = (snapshot or {}).get("decision_weights") if isinstance(snapshot, dict) else None
    weights = _normalize_weights(live_weights, _artifact_decision_weights(artifacts))
    if not sentiment_active:
        weights["sentiment"] = 0.0
    return _normalize_weights(weights, DEFAULT_DECISION_WEIGHTS)


def _component_weights(snapshot: dict | None, artifacts) -> dict[str, float]:
    live_weights = (snapshot or {}).get("component_weights") if isinstance(snapshot, dict) else None
    return _normalize_weights(live_weights, _artifact_component_weights(artifacts))


def _technical_score(row) -> float:
    score = 0.5
    bullish_macd = row["macd"] > row["macd_signal"]

    if row["rsi"] < 40:
        score += 0.15
        if bullish_macd:
            score += 0.12
    elif row["rsi"] > 60:
        score -= 0.10
        if not bullish_macd:
            score -= 0.12

    score += 0.08 if bullish_macd else -0.08
    score += 0.05 if row["rsi_slope"] > 0 else -0.05
    score += 0.04 if row["momentum_6h"] > 0 else -0.04
    score += 0.05 if row["momentum_24h"] > 0 else -0.05
    score += 0.04 if row["return_1h_lag1"] > 0 else -0.04
    score += 0.03 if row["return_1h_lag3"] > 0 else -0.03

    if row["sma_20_gap"] > 0 and row["ema_20_gap"] > 0:
        score += 0.08
    elif row["sma_20_gap"] < 0 and row["ema_20_gap"] < 0:
        score -= 0.08

    if row["volume_ratio"] > 1.05 and row["obv_z"] > 0:
        score += 0.07
    elif row["volume_ratio"] > 1.05 and row["obv_z"] < 0:
        score -= 0.07

    if row["atr_ratio"] > 0.03:
        score = 0.5 + (score - 0.5) * 0.8

    return round(max(0.0, min(1.0, score)), 4)


def _sentiment_score(snapshot: dict) -> float:
    weighted = snapshot.get("weighted_score")
    if weighted is None:
        return 0.5
    article_count = max(0.0, float(snapshot.get("article_count") or 0.0))
    if article_count < 2:
        return 0.5
    signal_weight = np.log1p(article_count)
    scaled_sentiment = float(np.clip(float(weighted) * signal_weight * 4.5, -2.0, 2.0))
    sentiment_score = 0.5 + 0.25 * np.tanh(scaled_sentiment)
    if abs(sentiment_score - 0.5) < 0.05:
        return 0.5
    
    mean_val = 0.5
    sentiment_score = sentiment_score - mean_val
    sentiment_score = sentiment_score / 0.15
    sentiment_score = 0.5 + 0.1 * sentiment_score
    
    return float(np.clip(sentiment_score, 0.35, 0.65))





def _resolve_final_signal(
    score: float,
    hold_margin: float,
    secondary_state: dict,
    model_actions: list[str],
    buy_threshold: float,
) -> tuple[str, str, float]:
    confidence = round(abs(score - 0.5) * 2, 4)
    base_action = "BUY" if score >= buy_threshold else "SELL"
    aligned_models = model_actions.count(base_action)

    if confidence > HIGH_CONFIDENCE_THRESHOLD:
        return base_action, f"STRONG {base_action}", confidence

    if confidence < LOW_CONFIDENCE_THRESHOLD:
        if (not secondary_state["conflict"]) and secondary_state["bias"] != "HOLD" and secondary_state["vote_strength"] >= 2:
            return str(secondary_state["bias"]), str(secondary_state["bias"]), confidence
        if aligned_models >= 2:
            return base_action, base_action, confidence
        return "HOLD", "HOLD", confidence

    if abs(score - 0.5) < hold_margin:
        if (not secondary_state["conflict"]) and secondary_state["bias"] != "HOLD":
            return str(secondary_state["bias"]), str(secondary_state["bias"]), confidence
        if aligned_models >= 2 and model_actions.count("HOLD") <= 1:
            return base_action, base_action, confidence
        return "HOLD", "HOLD", confidence

    return base_action, base_action, confidence


def _predicted_price(current_price: float, predicted_return: float) -> float:
    return current_price * (1.0 + float(predicted_return))


def _threshold_scaled_return(score: float, buy_threshold: float, adaptive_threshold: float) -> float:
    clipped_score = float(np.clip(score, 0.0, 1.0))
    threshold = float(np.clip(buy_threshold, 0.01, 0.99))
    if clipped_score >= threshold:
        strength = (clipped_score - threshold) / max(1.0 - threshold, 1e-6)
    else:
        strength = -((threshold - clipped_score) / max(threshold, 1e-6))
    return float(strength * adaptive_threshold)


def run_decision(STOCKS: Dict[str, List[str]], mode="LIVE"):
    assert mode == "LIVE", "run_decision is exclusively for LIVE mode."
    artifacts = load_pipeline_artifacts()
    results = []

    def _safe_float(val, default):
        v = pd.to_numeric(val, errors="coerce")
        return default if pd.isna(v) else float(v)


    try:
        weight_snapshot = get_live_weight_snapshot()
    except Exception as exc:
        logger.warning("Falling back to artifact weights because live weight snapshot failed: %s", exc)
        weight_snapshot = {}

    component_weights = _component_weights(weight_snapshot, artifacts)
    logger.info(
        "Using live component weights=%s and decision-weight snapshot=%s",
        component_weights,
        (weight_snapshot or {}).get("decision_weights") or _artifact_decision_weights(artifacts),
    )

    for _, symbols in STOCKS.items():
        for symbol in symbols:
            try:
                live_row = build_live_feature_row(symbol, build_sentiment_aggregate, mode=mode)
                if live_row is None:
                    logger.warning("Skipping %s because live feature row is unavailable.", symbol)
                    continue

                sentiment_snapshot = get_live_sentiment_snapshot(symbol, mode=mode)
                sentiment_active = sentiment_snapshot["available"] and sentiment_snapshot["signal"] in {"BUY", "SELL"}
                live_weights = _decision_weights(weight_snapshot, artifacts, sentiment_active)

                ensemble = predict_ensemble(live_row, component_weights=component_weights)
                technical_score = float(np.clip(ensemble["technical_selector_score"], 0.4, 0.6))
                sentiment_score = float(_sentiment_score(sentiment_snapshot))
                ensemble_score_raw = float(np.clip(ensemble["ensemble_score"], 0.4, 0.6))
                
                # Force strict formula with newly re-calibrated defaults
                live_weights["technical"] = 0.45
                live_weights["ensemble"] = 0.30
                live_weights["sentiment"] = 0.25

                final_score = float(
                    live_weights["technical"] * technical_score
                    + live_weights["sentiment"] * sentiment_score
                    + live_weights["ensemble"] * ensemble_score_raw
                )
                if abs(final_score - 0.5) < 0.04:
                    final_score = 0.5
                final_score = float(np.clip(final_score, 0.4, 0.6))
                confidence = abs(final_score - 0.5)
                
                # Debugging logs
                logger.debug(f"{symbol} - technical_score: {technical_score}, ml_score: {ensemble_score_raw}, sentiment_score: {sentiment_score}, final_score: {final_score}")

                # Rigid decision logic (initial pass)
                if final_score > 0.52:
                    final_action = "BUY"
                    signal_strength = "STRONG BUY" if confidence > 0.15 else "BUY"
                elif final_score < 0.48:
                    final_action = "SELL"
                    signal_strength = "STRONG SELL" if confidence > 0.15 else "SELL"
                else:
                    final_action = "HOLD"
                    signal_strength = "HOLD"

                buy_threshold = 0.52
                adaptive_threshold = float(
                    ensemble.get("adaptive_threshold")
                    or adaptive_label_threshold(
                        float(live_row["atr_ratio"]),
                        float(live_row.get("trend_strength", 0.0)),
                        floor=artifacts.threshold,
                    )
                )

                technical_action = "BUY" if technical_score >= 0.52 else ("SELL" if technical_score <= 0.48 else "HOLD")
                technical_strength = f"STRONG {technical_action}" if abs(technical_score - 0.5) > 0.15 else technical_action
                ensemble_action = ensemble["ensemble_prediction"]
                ensemble_strength = ensemble.get("ensemble_signal_strength", ensemble_action)
                sentiment_action = "BUY" if sentiment_score > 0.54 else ("SELL" if sentiment_score < 0.46 else "HOLD")
                secondary_state = secondary_indicator_state(live_row.to_frame().T)

                technical_return = _threshold_scaled_return(technical_score, buy_threshold, adaptive_threshold)
                sentiment_return = _threshold_scaled_return(sentiment_score, buy_threshold, adaptive_threshold)
                overall_return = 0.0 if final_action == "HOLD" else _threshold_scaled_return(final_score, buy_threshold, adaptive_threshold)

                reasons = []
                reasons.append(f"Applied weighted score logic resulting in {final_action} with {confidence:.3f} confidence.")
                if live_weights["sentiment"] == 0.0:
                    reasons.append("Sentiment was ignored due to low signal conviction.")

                reasons.extend(secondary_state["reasons"])

                if sentiment_snapshot["available"]:
                    weighted_sentiment = float(sentiment_snapshot["weighted_score"] or 0.0)
                    if sentiment_action == "BUY":
                        reasons.append(f"Positive sentiment contribution ({weighted_sentiment:.2f})")
                    elif sentiment_action == "SELL":
                        reasons.append(f"Negative sentiment contribution ({weighted_sentiment:.2f})")
                    else:
                        reasons.append(f"Sentiment held neutral ({weighted_sentiment:.2f})")
                else:
                    reasons.append(f"Sentiment unavailable: {sentiment_snapshot['reason']}")

                if live_row["atr_ratio"] > 0.03:
                    reasons.append("High ATR reduced conviction")

                current_price = float(live_row["Close"])
                return_1d = float(live_row.get("return_1d", 0.0))
                previous_close = current_price / (1.0 + return_1d) if return_1d != -1 else current_price
                volatility = float(live_row.get("volatility_24h", 0.0))

                if volatility > 0.03:
                    risk_level = "High"
                elif volatility > 0.015:
                    risk_level = "Medium"
                else:
                    risk_level = "Low"

                if confidence > 0.18:
                    priority = "High"
                elif confidence > 0.10:
                    priority = "Medium"
                else:
                    priority = "Low"

                logger.info(
                    "Scores for %s - tech: %.4f | sent: %.4f | ens: %.4f | final: %.4f | conf: %.4f | hold_bias=%s",
                    symbol,
                    technical_score,
                    sentiment_score,
                    ensemble_score_raw,
                    final_score,
                    confidence,
                    final_action == "HOLD",
                )

                results.append(
                    {
                        "symbol": symbol,
                        "prediction_time": live_row["timestamp"].to_pydatetime(),
                        "time_rounded": live_row["time_rounded"].to_pydatetime(),
                        "target_time": (live_row["timestamp"] + timedelta(hours=PREDICTION_HORIZON_HOURS)).to_pydatetime(),
                        "horizon_minutes": PREDICTION_HORIZON_HOURS * 60,
                        "entry_price": round(current_price, 2),
                        "predicted_price": round(_predicted_price(current_price, overall_return), 2),
                        "previous_close": round(previous_close, 2),
                        "priority": priority,
                        "risk_level": risk_level,
                        "pattern": live_row.get("pattern", "Neutral"),
                        "support": round(_safe_float(live_row.get("support_20d"), 0.0), 2),
                        "resistance": round(_safe_float(live_row.get("resistance_20d"), 0.0), 2),
                        "ml_probability": round(ensemble_score_raw * 100, 2),
                        "trend_probability": round(technical_score * 100, 2),
                        "technical_score": technical_score,
                        "sentiment_score": sentiment_score,
                        "ensemble_score": ensemble_score_raw,
                        "overall_score": round(final_score, 4),
                        "technical_predicted_return": round(technical_return, 6),
                        "sentiment_predicted_return": round(sentiment_return, 6),
                        "ensemble_predicted_return": ensemble["ensemble_predicted_return"],
                        "overall_predicted_return": round(float(overall_return), 6),
                        "technical_prediction": technical_action,
                        "sentiment_prediction": sentiment_action,
                        "ensemble_prediction": ensemble_action,
                        "final_prediction": final_action,
                        "action": final_action,
                        "confidence": confidence,
                        "signal_strength": signal_strength,
                        "news_sentiment_score": sentiment_snapshot["score"],
                        "news_weighted_sentiment": sentiment_snapshot["weighted_score"],
                        "news_sentiment_label": sentiment_snapshot["label"],
                        "sentiment_available": sentiment_snapshot["available"],
                        "sentiment_source": sentiment_snapshot["source"],
                        "current_price": round(current_price, 2),
                        "rsi": round(_safe_float(live_row.get("rsi"), 50.0), 2),
                        "macd": round(_safe_float(live_row.get("macd"), 0.0), 4),
                        "macd_signal": round(_safe_float(live_row.get("macd_signal"), 0.0), 4),
                        "obv_z": round(_safe_float(live_row.get("obv_z"), 0.0), 4),
                        "atr_ratio": round(_safe_float(live_row.get("atr_ratio"), 0.0), 4),
                        "volume_ratio": round(_safe_float(live_row.get("volume_ratio"), 1.0), 4),
                        "volume_spike": round(_safe_float(live_row.get("volume_spike"), 0.0), 4),
                        "trend_strength": round(_safe_float(live_row.get("trend_strength"), 0.0), 4),
                        "reasons": reasons,
                        "metadata_json": {
                            "weights": {
                                "technical": SOFT_VOTE_TECHNICAL_WEIGHT if sentiment_active else 1.0,
                                "sentiment": SOFT_VOTE_SENTIMENT_WEIGHT if sentiment_active else 0.0,
                                "ensemble_confirmation": live_weights["ensemble"],
                            },
                            "live_weight_snapshot": live_weights,
                            "component_weights": component_weights,
                            "adaptive_threshold": round(float(adaptive_threshold), 6),
                            "buy_threshold": round(float(buy_threshold), 6),
                            "atr_ratio": round(float(live_row["atr_ratio"]), 6),
                            "trend_strength": round(float(live_row.get("trend_strength", 0.0)), 6),
                            "volume_spike": round(float(live_row.get("volume_spike", 0.0)), 6),
                            "technical_strength": technical_strength,
                            "ensemble_strength": ensemble_strength,
                            "sentiment_reason": sentiment_snapshot["reason"],
                            "selected_model": ensemble.get("selected_model"),
                            "selected_model_confidence": ensemble.get("selected_model_confidence"),
                            "selector_confidence": ensemble.get("selector_confidence"),
                            "hybrid_mode": ensemble.get("hybrid_mode"),
                            "secondary_indicator_bias": ensemble.get("secondary_indicator_bias"),
                            "secondary_indicator_conflict": ensemble.get("secondary_indicator_conflict"),
                            "ensemble_components": {
                                "technical_selector_score": ensemble["technical_selector_score"],
                                "extra_trees_prob": ensemble["extra_trees_prob"],
                                "lightgbm_prob": ensemble["lightgbm_prob"],
                                "xgboost_prob": ensemble["xgboost_prob"],
                                "extra_trees_score": ensemble.get("extra_trees_score", ensemble.get("extra_trees_prob")),
                                "lightgbm_score": ensemble.get("lightgbm_score", ensemble.get("lightgbm_prob")),
                                "xgboost_score": ensemble.get("xgboost_score", ensemble.get("xgboost_prob")),
                                "weighted_ensemble_score": ensemble["weighted_ensemble_score"],
                                "stacked_ensemble_score": ensemble.get("stacked_ensemble_score"),
                                "selected_model_score": ensemble.get("selected_model_score"),
                            },
                        },
                    }
                )
            except Exception as exc:
                logger.exception("Skipping %s due to decision error: %s", symbol, exc)

    buy_count = sum(1 for result in results if result["final_prediction"] == "BUY")
    sell_count = sum(1 for result in results if result["final_prediction"] == "SELL")
    hold_count = sum(1 for result in results if result["final_prediction"] == "HOLD")
    hold_ratio = round((hold_count / len(results)) * 100, 2) if results else 0.0

    if results:
        avg_confidence = np.mean([result["confidence"] for result in results])
        scores = [result["overall_score"] for result in results]
        score_range = [min(scores), max(scores)]
    else:
        avg_confidence = 0.0
        score_range = [0.5, 0.5]

    total_preds = len(results)
    class_distribution = {
        "BUY": round((buy_count / total_preds) * 100, 2) if total_preds else 0.0,
        "SELL": round((sell_count / total_preds) * 100, 2) if total_preds else 0.0,
        "HOLD": round((hold_count / total_preds) * 100, 2) if total_preds else 0.0,
    }

    logger.info(
        "Decision engine stats: %s",
        {
            "buy_count": buy_count,
            "sell_count": sell_count,
            "hold_count": hold_count,
            "hold_ratio_percent": hold_ratio,
            "class_distribution_percent": class_distribution,
            "avg_confidence": round(float(avg_confidence), 4),
            "score_range": [round(float(score), 4) for score in score_range],
        },
    )

    return results
