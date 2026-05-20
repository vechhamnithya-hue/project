import logging
import os
from functools import lru_cache
from typing import Dict

import joblib
import numpy as np
import pandas as pd

from features.feature_pipeline import load_pipeline_artifacts
from models.training_dataset import adaptive_label_threshold
from features.indicators_helper import secondary_indicator_state, normalize_component_weights

logger = logging.getLogger(__name__)

MODEL_DIR = "models"
EXTRA_TREES_PATH = os.path.join(MODEL_DIR, "extra_trees_classifier.pkl")
LIGHTGBM_PATH = os.path.join(MODEL_DIR, "lightgbm_classifier.pkl")
XGBOOST_PATH = os.path.join(MODEL_DIR, "xgboost_classifier.pkl")
META_MODEL_PATH = os.path.join(MODEL_DIR, "meta_model.pkl")
SELECTOR_MODEL_NAMES = ["technical", "extra_trees", "lightgbm", "xgboost"]
DEFAULT_COMPONENT_WEIGHTS = {
    "technical": 0.20,
    "extra_trees": 0.15,
    "lightgbm": 0.25,
    "xgboost": 0.40,
}
DEFAULT_BUY_THRESHOLD = 0.42
LOW_CONFIDENCE_THRESHOLD = 0.15
HIGH_CONFIDENCE_THRESHOLD = 0.60
SELECTOR_HIGH_CONFIDENCE = 0.62


@lru_cache(maxsize=1)
def _load_models():
    missing = [path for path in (EXTRA_TREES_PATH, LIGHTGBM_PATH, XGBOOST_PATH) if not os.path.exists(path)]
    if missing:
        raise RuntimeError(f"Missing trained model artifacts: {missing}. Run train_model.py first.")
    return {
        "extra_trees": joblib.load(EXTRA_TREES_PATH),
        "lightgbm": joblib.load(LIGHTGBM_PATH),
        "xgboost": joblib.load(XGBOOST_PATH),
    }

def _technical_selector_score(frame: pd.DataFrame) -> np.ndarray:
    frame = frame.copy()
    required_columns = [
        "rsi",
        "macd",
        "macd_signal",
        "rsi_slope",
        "return_1d",
        "return_3d",
        "momentum_6h",
        "momentum_24h",
        "return_1h_lag1",
        "return_1h_lag3",
        "sma_20_gap",
        "ema_20_gap",
        "volume_ratio",
        "obv_z",
        "volatility_24h",
        "atr_ratio",
    ]
    for column in required_columns:
        if column not in frame.columns:
            frame[column] = 0.0
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)

    score = np.full(len(frame), 0.5)
    bullish_macd = frame["macd"] > frame["macd_signal"]

    score += np.where(frame["rsi"] < 40, 0.15, np.where(frame["rsi"] > 60, -0.10, 0.0))
    score += np.where(bullish_macd, 0.12, -0.12)
    score += np.where(frame["rsi_slope"] > 0, 0.06, -0.06)
    score += np.where(frame["return_1d"] > 0, 0.05, -0.05)
    score += np.where(frame["return_3d"] > 0, 0.05, -0.05)
    score += np.where(frame["momentum_6h"] > 0, 0.05, -0.05)
    score += np.where(frame["momentum_24h"] > 0, 0.07, -0.07)
    score += np.where(frame["return_1h_lag1"] > 0, 0.04, -0.04)
    score += np.where(frame["return_1h_lag3"] > 0, 0.03, -0.03)
    score += np.where((frame["rsi"] < 40) & bullish_macd, 0.18, 0.0)
    score += np.where((frame["rsi"] > 60) & (~bullish_macd), -0.18, 0.0)
    score += np.where(
        (frame["sma_20_gap"] > 0) & (frame["ema_20_gap"] > 0),
        0.08,
        np.where((frame["sma_20_gap"] < 0) & (frame["ema_20_gap"] < 0), -0.08, 0.0),
    )
    score += np.where(
        (frame["volume_ratio"] > 1.05) & (frame["obv_z"] > 0),
        0.07,
        np.where((frame["volume_ratio"] > 1.05) & (frame["obv_z"] < 0), -0.07, 0.0),
    )
    score = np.where(frame["volatility_24h"] > 0.015, 0.5 + (score - 0.5) * 0.8, score)
    score = np.where(frame["atr_ratio"] > 0.03, 0.5 + (score - 0.5) * 0.85, score)
    return np.clip(score, 0.0, 1.0)


def _build_meta_frame(technical_prob: np.ndarray, extra_prob: np.ndarray, lightgbm_prob: np.ndarray, xgboost_prob: np.ndarray, scaled_df: pd.DataFrame) -> pd.DataFrame:
    technical_prob = np.asarray(technical_prob, dtype=float)
    extra_prob = np.asarray(extra_prob, dtype=float)
    lightgbm_prob = np.asarray(lightgbm_prob, dtype=float)
    xgboost_prob = np.asarray(xgboost_prob, dtype=float)
    technical_confidence = np.abs(technical_prob - 0.5)
    extra_confidence = np.abs(extra_prob - 0.5)
    lightgbm_confidence = np.abs(lightgbm_prob - 0.5)
    xgboost_confidence = np.abs(xgboost_prob - 0.5)
    agreement = (np.sign(technical_prob - 0.5) == np.sign(xgboost_prob - 0.5)).astype(float)
    best_model_signal = np.where(technical_confidence > xgboost_confidence, technical_prob, xgboost_prob)
    best_model_confidence = np.maximum(technical_confidence, xgboost_confidence)
    all_model_agreement = (
        (np.sign(technical_prob - 0.5) == np.sign(lightgbm_prob - 0.5))
        & (np.sign(lightgbm_prob - 0.5) == np.sign(xgboost_prob - 0.5))
    ).astype(float)
    meta_base = pd.DataFrame(
        {
            "technical_prob": technical_prob,
            "extra_trees_prob": extra_prob,
            "lightgbm_prob": lightgbm_prob,
            "xgboost_prob": xgboost_prob,
            "agreement_tech_xgb": agreement,
            "technical_confidence": technical_confidence,
            "extra_trees_confidence": extra_confidence,
            "lightgbm_confidence": lightgbm_confidence,
            "xgboost_confidence": xgboost_confidence,
            "best_model_signal": best_model_signal,
            "best_model_confidence": best_model_confidence,
            "all_model_agreement": all_model_agreement,
            "xgboost_vs_technical_gap": xgboost_prob - technical_prob,
        }
    )
    return pd.concat([meta_base.reset_index(drop=True), scaled_df.reset_index(drop=True)], axis=1)


def _sharpen_score(score: float, factor: float) -> float:
    return float(np.clip(0.5 + (score - 0.5) * factor, 0.0, 1.0))


def _blend_weighted_and_stacked(weighted_score: float, stacked_score: float, base_blend: float) -> float:
    stack_confidence = abs(stacked_score - 0.5) * 2
    adaptive_blend = float(np.clip(base_blend + (stack_confidence - 0.5) * 0.25, 0.35, 0.85))
    return float((adaptive_blend * stacked_score) + ((1.0 - adaptive_blend) * weighted_score))


def _threshold_scaled_return(score: float, buy_threshold: float, adaptive_threshold: float) -> float:
    clipped_score = float(np.clip(score, 0.0, 1.0))
    threshold = float(np.clip(buy_threshold, 0.01, 0.99))
    if clipped_score >= threshold:
        strength = (clipped_score - threshold) / max(1.0 - threshold, 1e-6)
    else:
        strength = -((threshold - clipped_score) / max(threshold, 1e-6))
    return float(strength * adaptive_threshold)


def _normalize_component_weights(weights: Dict[str, float] | None) -> Dict[str, float]:
    return normalize_component_weights(weights, DEFAULT_COMPONENT_WEIGHTS)


def _resolve_signal(
    score: float,
    hold_margin: float,
    secondary_state: Dict[str, object],
    low_conf_threshold: float,
    buy_threshold: float,
) -> tuple[str, str, float]:
    confidence = round(abs(score - 0.5) * 2, 4)
    base_signal = "BUY" if score >= buy_threshold else "SELL"

    if confidence > HIGH_CONFIDENCE_THRESHOLD:
        return base_signal, f"STRONG {base_signal}", confidence

    if confidence < low_conf_threshold:
        if (not secondary_state["conflict"]) and secondary_state["bias"] != "HOLD" and secondary_state["vote_strength"] >= 2:
            return str(secondary_state["bias"]), str(secondary_state["bias"]), confidence
        return "HOLD", "HOLD", confidence

    if abs(score - 0.5) < hold_margin:
        if (not secondary_state["conflict"]) and secondary_state["bias"] != "HOLD":
            return str(secondary_state["bias"]), str(secondary_state["bias"]), confidence
        return "HOLD", "HOLD", confidence

    return base_signal, base_signal, confidence


def predict_ensemble(feature_row: Dict[str, float] | pd.Series, component_weights: Dict[str, float] | None = None) -> Dict[str, float]:
    artifacts = load_pipeline_artifacts()
    models = _load_models()

    if isinstance(feature_row, pd.Series):
        frame = pd.DataFrame([feature_row.to_dict()])
    else:
        frame = pd.DataFrame([feature_row])

    if "symbol_code" not in frame.columns:
        symbol_to_code = dict(getattr(artifacts, "symbol_to_code", {}) or {})
        symbol_value = frame.iloc[0].get("symbol")
        frame["symbol_code"] = float(symbol_to_code.get(symbol_value, 0.0))

    for column in artifacts.feature_columns:
        if column not in frame.columns:
            frame[column] = np.nan

    ordered = frame[artifacts.feature_columns].copy()
    
    nan_counts = ordered.isna().sum().sum()
    if nan_counts > 0:
        logger.warning(f"[Validation 2/3] ML Prediction Safe-Guard: Input contains {nan_counts} NaNs. Enforcing missing value protocol.")

    for column in artifacts.feature_columns:
        fallback = float(artifacts.fill_values.get(column, 0.0))
        if pd.isna(fallback):
            fallback = 0.0
        ordered[column] = pd.to_numeric(ordered[column], errors="coerce").fillna(fallback)
        
    ordered = ordered.fillna(0.0)

    scaled = artifacts.scaler.transform(ordered)
    scaled_df = pd.DataFrame(scaled, columns=artifacts.feature_columns)

    # Extract probabilities from CalibratedClassifierCV
    extra_prob_full = np.array([c.predict_proba(scaled_df) for c in models["extra_trees"].calibrated_classifiers_]).mean(axis=0)
    lightgbm_prob_full = np.array([c.predict_proba(scaled_df) for c in models["lightgbm"].calibrated_classifiers_]).mean(axis=0)
    xgboost_prob_full = np.array([c.predict_proba(scaled_df) for c in models["xgboost"].calibrated_classifiers_]).mean(axis=0)

    technical_prob = float(_technical_selector_score(frame)[0])
    extra_prob = float(0.5 + (extra_prob_full[0, 1] - extra_prob_full[0, 0]) / 2.0)
    lightgbm_prob = float(0.5 + (lightgbm_prob_full[0, 1] - lightgbm_prob_full[0, 0]) / 2.0)
    xgboost_prob = float(0.5 + (xgboost_prob_full[0, 1] - xgboost_prob_full[0, 0]) / 2.0)
    ml_weights = getattr(artifacts, "ensemble_weights", {"extra_trees": 0.2, "lightgbm": 0.3, "xgboost": 0.5})

    weighted_score = (
        ml_weights.get("extra_trees", 0.0) * extra_prob +
        ml_weights.get("lightgbm", 0.0) * lightgbm_prob +
        ml_weights.get("xgboost", 0.0) * xgboost_prob
    )
    
    hybrid_mode = "weighted"
    ensemble_score = _sharpen_score(weighted_score, artifacts.ensemble_sharpen_factor)

    current_atr_ratio = float(pd.to_numeric(frame.get("atr_ratio", pd.Series([0.0])).iloc[0], errors="coerce"))
    current_trend_strength = float(pd.to_numeric(frame.get("trend_strength", pd.Series([0.0])).iloc[0], errors="coerce"))
    adaptive_threshold = adaptive_label_threshold(current_atr_ratio, current_trend_strength, floor=artifacts.threshold)
    buy_threshold = float(getattr(artifacts, "buy_probability_threshold", DEFAULT_BUY_THRESHOLD))

    # Map score strength back onto the same adaptive threshold used by labeling.
    ensemble_predicted_return = _threshold_scaled_return(ensemble_score, buy_threshold, adaptive_threshold)
    hold_margin = artifacts.ensemble_hold_margin
    secondary_state = secondary_indicator_state(frame)
    ensemble_prediction, signal_strength, confidence = _resolve_signal(
        ensemble_score,
        hold_margin,
        secondary_state,
        LOW_CONFIDENCE_THRESHOLD,
        buy_threshold,
    )

    return {
        "extra_trees_prob": round(extra_prob, 4),
        "lightgbm_prob": round(lightgbm_prob, 4),
        "xgboost_prob": round(xgboost_prob, 4),
        "technical_selector_score": round(technical_prob, 4),
        "ensemble_predicted_return": round(float(ensemble_predicted_return), 6),
        "ensemble_score": round(ensemble_score, 4),
        "weighted_ensemble_score": round(weighted_score, 4),
        "ensemble_prediction": ensemble_prediction,
        "ensemble_confidence": confidence,
        "ensemble_signal_strength": signal_strength,
        "adaptive_threshold": round(float(adaptive_threshold), 6),
        "trend_strength": round(float(current_trend_strength), 4),
        "hybrid_mode": hybrid_mode,
        "component_weights": {name: round(weight, 4) for name, weight in ml_weights.items()},
        "secondary_indicator_bias": secondary_state["bias"],
        "secondary_indicator_conflict": bool(secondary_state["conflict"]),
        "secondary_indicator_reasons": list(secondary_state["reasons"]),
        "volume_spike": secondary_state["volume_spike"],
    }
