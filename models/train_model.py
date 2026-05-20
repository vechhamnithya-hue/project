import json
import logging
import os
from collections import Counter
from itertools import product
from typing import Dict, Iterable, List, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from core.config_stocks import STOCKS
from core.database import save_model_accuracy
from features.feature_pipeline import PipelineArtifacts
from models.training_dataset import FEATURE_COLUMNS, load_postgres_training_frame

logger = logging.getLogger(__name__)

MODEL_DIR = "models"
EXTRA_TREES_PATH = os.path.join(MODEL_DIR, "extra_trees_classifier.pkl")
LIGHTGBM_PATH = os.path.join(MODEL_DIR, "lightgbm_classifier.pkl")
XGBOOST_PATH = os.path.join(MODEL_DIR, "xgboost_classifier.pkl")
PIPELINE_META_PATH = os.path.join(MODEL_DIR, "pipeline_meta.pkl")
TRAINING_SUMMARY_PATH = os.path.join(MODEL_DIR, "training_summary.json")

TRAIN_DAYS = 365
TEST_DAYS = 90
N_SPLITS = 4
THRESHOLD = 0.004
MIN_EVALUATED_SAMPLES = 100
ENSEMBLE_WEIGHTS = {"extra_trees": 0.15, "lightgbm": 0.25, "xgboost": 0.60}
DECISION_WEIGHTS = {"technical": 0.15, "sentiment": 0.35, "ensemble": 0.50}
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
    "atr_ratio",
    "volume_ratio",
    "hl_spread",
    "oc_change",
    "return_1d",
    "return_3d",
    "rsi_slope",
    "return_1h",
    "return_2h",
    "return_6h",
    "return_1h_lag1",
    "return_1h_lag3",
    "volatility_6h",
    "volatility_24h",
    "momentum_6h",
    "momentum_24h",
    "return_5d",
    "macd_histogram",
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


def _flatten_symbols() -> List[str]:
    return list(dict.fromkeys(sum(STOCKS.values(), [])))


def _split_train_test(dataset: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    timestamps = pd.to_datetime(dataset["timestamp"], utc=True)
    earliest_timestamp = timestamps.min()
    latest_timestamp = timestamps.max()
    available_days = (latest_timestamp - earliest_timestamp).days
    required_days = TRAIN_DAYS + TEST_DAYS
    if available_days < required_days:
        raise RuntimeError(
            "Insufficient PostgreSQL history for a 1-year / 90-day split. "
            f"Need at least {required_days} days, but only have {available_days} days "
            f"from {earliest_timestamp.isoformat()} to {latest_timestamp.isoformat()}."
        )
    test_start = latest_timestamp - pd.Timedelta(days=TEST_DAYS)
    train_start = test_start - pd.Timedelta(days=TRAIN_DAYS)

    train_df = dataset[(dataset["timestamp"] >= train_start) & (dataset["timestamp"] < test_start)].copy()
    test_df = dataset[dataset["timestamp"] >= test_start].copy()
    if train_df.empty or test_df.empty:
        raise RuntimeError("Train/test split produced no rows. Check stock_prices coverage in PostgreSQL.")
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True), train_start, test_start


def _compute_fill_values(df: pd.DataFrame, feature_columns: Iterable[str]) -> Dict[str, float]:
    fills = {}
    for column in feature_columns:
        series = pd.to_numeric(df[column], errors="coerce")
        fills[column] = float(series.median()) if series.notna().any() else 0.0
    return fills


def _prepare_features(
    train_df: pd.DataFrame,
    other_df: pd.DataFrame,
    feature_columns: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler, Dict[str, float]]:
    fill_values = _compute_fill_values(train_df, feature_columns)
    train_clean = train_df.copy()
    other_clean = other_df.copy()
    for column in feature_columns:
        train_clean[column] = pd.to_numeric(train_clean[column], errors="coerce").fillna(fill_values[column])
        other_clean[column] = pd.to_numeric(other_clean[column], errors="coerce").fillna(fill_values[column])

    scaler = StandardScaler()
    scaler.fit(train_clean[feature_columns])
    train_scaled = pd.DataFrame(scaler.transform(train_clean[feature_columns]), columns=feature_columns, index=train_clean.index)
    other_scaled = pd.DataFrame(scaler.transform(other_clean[feature_columns]), columns=feature_columns, index=other_clean.index)
    return train_scaled, other_scaled, scaler, fill_values


def _prepare_subset_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    subset_fill = _compute_fill_values(train_df, feature_columns)
    train_subset = train_df.copy()
    test_subset = test_df.copy()
    for column in feature_columns:
        train_subset[column] = pd.to_numeric(train_subset[column], errors="coerce").fillna(subset_fill[column])
        test_subset[column] = pd.to_numeric(test_subset[column], errors="coerce").fillna(subset_fill[column])

    scaler = StandardScaler()
    scaler.fit(train_subset[feature_columns])
    train_scaled = pd.DataFrame(scaler.transform(train_subset[feature_columns]), columns=feature_columns, index=train_subset.index)
    test_scaled = pd.DataFrame(scaler.transform(test_subset[feature_columns]), columns=feature_columns, index=test_subset.index)
    return train_scaled, test_scaled


def _make_model(model_name: str, params: Dict[str, float]):
    if model_name == "extra_trees":
        return ExtraTreesClassifier(random_state=42, n_jobs=1, class_weight="balanced", **params)
    if model_name == "lightgbm":
        return LGBMClassifier(random_state=42, verbose=-1, n_jobs=1, objective="multiclass", num_class=3, class_weight="balanced", **params)
    if model_name == "xgboost":
        return XGBClassifier(objective="multi:softprob", num_class=3, random_state=42, n_jobs=1, **params)
    raise ValueError(f"Unsupported model {model_name}")


def _param_grid(model_name: str) -> List[Dict[str, float]]:
    if model_name == "extra_trees":
        return [
            {"n_estimators": n, "max_depth": d, "min_samples_leaf": leaf}
            for n, d, leaf in product([300, 500], [10, 14], [4, 6])
        ]
    if model_name == "lightgbm":
        return [
            {
                "n_estimators": n,
                "learning_rate": lr,
                "num_leaves": leaves,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "min_child_samples": 40,
            }
            for n, lr, leaves in product([250, 400], [0.03, 0.05], [31, 63])
        ]
    if model_name == "xgboost":
        return [
            {
                "n_estimators": n,
                "learning_rate": lr,
                "max_depth": depth,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "min_child_weight": 3,
            }
            for n, lr, depth in product([300, 450], [0.03, 0.05], [4, 6])
        ]
    raise ValueError(f"Unsupported model {model_name}")


def _ensemble_score(extra_prob: np.ndarray, lightgbm_prob: np.ndarray, xgboost_prob: np.ndarray) -> np.ndarray:
    return np.clip(
        ENSEMBLE_WEIGHTS["extra_trees"] * extra_prob
        + ENSEMBLE_WEIGHTS["lightgbm"] * lightgbm_prob
        + ENSEMBLE_WEIGHTS["xgboost"] * xgboost_prob,
        0.0,
        1.0,
    )


def _select_model(model_name: str, X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[object, Dict[str, float], List[dict]]:
    splitter = TimeSeriesSplit(n_splits=N_SPLITS)
    best_model = None
    best_params = None
    best_score = -np.inf
    cv_results = []

    for params in _param_grid(model_name):
        fold_scores = []
        for train_idx, valid_idx in splitter.split(X_train):
            X_fold_train = X_train.iloc[train_idx]
            y_fold_train = y_train.iloc[train_idx]
            X_fold_valid = X_train.iloc[valid_idx]
            y_fold_valid = y_train.iloc[valid_idx]

            model = _make_model(model_name, params)
            weights = compute_sample_weight('balanced', y_fold_train)
            
            fit_kwargs = {}
            if model_name in ["extra_trees", "lightgbm", "xgboost"]:
                fit_kwargs["sample_weight"] = weights

            model.fit(X_fold_train, y_fold_train, **fit_kwargs)
            pred_probs = model.predict_proba(X_fold_valid)[:, 1]
            pred_labels = np.where(pred_probs > 0.5, 1, 0)
            score = accuracy_score(y_fold_valid, pred_labels)
            fold_scores.append(score)

        avg_score = float(np.mean(fold_scores))
        cv_results.append({"model": model_name, "params": params, "directional_accuracy": round(avg_score * 100, 2)})
        if avg_score > best_score:
            best_score = avg_score
            best_params = params

    assert best_params is not None
    best_model = _make_model(model_name, best_params)
    calibrated_model = CalibratedClassifierCV(estimator=best_model, method="sigmoid", cv=3)
    
    full_weights = compute_sample_weight('balanced', y_train)
    fit_kwargs = {}
    if model_name in ["extra_trees", "lightgbm", "xgboost"]:
        fit_kwargs["sample_weight"] = full_weights
        
    calibrated_model.fit(X_train, y_train, **fit_kwargs)
    return calibrated_model, best_params, cv_results


def _metrics_block(actual_labels: pd.Series, predicted_probs: np.ndarray, label: str, evaluated_from, evaluated_to) -> Dict[str, object]:
    actual = np.array(actual_labels)
    final_signal = np.where(predicted_probs > 0.52, 1, np.where(predicted_probs < 0.48, 0, -1))
    final_signal = np.where(np.abs(predicted_probs - 0.5) < 0.04, -1, final_signal)
    
    total_samples = len(actual)
    mask = final_signal != -1
    evaluated = int(mask.sum())
    correct = int((actual[mask] == final_signal[mask]).sum()) if evaluated else 0
    accuracy = round((correct / evaluated) * 100, 2) if evaluated else 0.0
    buy_preds = int(np.sum(final_signal == 1))
    sell_preds = int(np.sum(final_signal == 0))
    print(f"\n[{label}] Total samples: {total_samples}")
    print(f"[{label}] Evaluated (non-HOLD): {evaluated}")
    print(f"[{label}] BUY predictions: {buy_preds}")
    print(f"[{label}] SELL predictions: {sell_preds}")
    print(f"[{label}] HOLD predictions: {np.sum(final_signal == -1)}\n")
    
    if label == "overall_system":
        assert sell_preds > 0, "Validation Failed: 0 SELL predictions found!"
        assert buy_preds > 0, "Validation Failed: 0 BUY predictions found!"

    return {
        "accuracy_percent": accuracy,
        "total_samples": total_samples,
        "evaluated_predictions": evaluated,
        "correct_predictions": correct,
        "evaluated_from": evaluated_from.to_pydatetime(),
        "evaluated_to": evaluated_to.to_pydatetime(),
        "metadata": {
            "model": label,
            "threshold": THRESHOLD,
            "minimum_sample_ok": evaluated >= MIN_EVALUATED_SAMPLES,
        },
    }


def _save_artifacts(extra_trees, lightgbm, xgboost, scaler, fill_values, selected_features, dynamic_weights):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(extra_trees, EXTRA_TREES_PATH)
    joblib.dump(lightgbm, LIGHTGBM_PATH)
    joblib.dump(xgboost, XGBOOST_PATH)
    artifacts = PipelineArtifacts(
        scaler=scaler,
        feature_columns=list(selected_features),
        technical_columns=list(TECHNICAL_COLUMNS),
        sentiment_columns=list(SENTIMENT_COLUMNS),
        fill_values=fill_values,
        threshold=THRESHOLD,
        ensemble_weights=ENSEMBLE_WEIGHTS,
        decision_weights=dynamic_weights,
    )
    joblib.dump(artifacts, PIPELINE_META_PATH)


def _compute_technical_return(df: pd.DataFrame, threshold: float) -> np.ndarray:
    score = np.full(len(df), 0.5)

    bullish_macd = df["macd"] > df["macd_signal"]
    bullish_trend = df["sma_20_gap"] > 0

    # 1. Magnitude-Aware Contributions
    # Scale RSI contribution based on distance from benchmark 50
    rsi_magnitude = np.clip(np.abs(df["rsi"] - 50) / 30.0, 0.0, 1.0)
    score += np.where(df["rsi"] < 50, 0.15 * rsi_magnitude, -0.15 * rsi_magnitude)
    
    # Scale MACD contribution based on histogram magnitude
    macd_hist = np.abs(df.get("macd_histogram", pd.Series(0.002, index=df.index)))
    macd_magnitude = np.clip(macd_hist / 0.002, 0.0, 1.0)
    score += np.where(bullish_macd, 0.08 + 0.04 * macd_magnitude, -0.08 - 0.04 * macd_magnitude)
    
    score += np.where(df["rsi_slope"] > 0, 0.04, -0.04)

    # 2. Add Minimum Movement Filter (Ignore very small price movements)
    valid_1d_movement = df["return_1d"].abs() > 0.001
    score += np.where(valid_1d_movement & (df["return_1d"] > 0), 0.08, 0.0)
    score += np.where(valid_1d_movement & (df["return_1d"] < 0), -0.08, 0.0)

    valid_3d_movement = df["return_3d"].abs() > 0.003
    score += np.where(valid_3d_movement & (df["return_3d"] > 0), 0.06, 0.0)
    score += np.where(valid_3d_movement & (df["return_3d"] < 0), -0.06, 0.0)

    score += np.where((df["momentum_6h"] > 0.001), 0.04, 0.0)
    score += np.where((df["momentum_6h"] < -0.001), -0.04, 0.0)
    score += np.where((df["momentum_24h"] > 0.002), 0.05, 0.0)
    score += np.where((df["momentum_24h"] < -0.002), -0.05, 0.0)

    # 3. Introduce Indicator Confluence (Agreement Logic)
    confluence_buy = bullish_macd & bullish_trend
    confluence_sell = (~bullish_macd) & (~bullish_trend)
    
    score += np.where(confluence_buy & (df["rsi"] < 45), 0.12, 0.0)
    score += np.where(confluence_sell & (df["rsi"] > 55), -0.12, 0.0)

    # Conflict reduction (If MACD and Trend disagree, slash conviction by 40%)
    conflict = bullish_macd ^ bullish_trend
    score = np.where(conflict, 0.5 + (score - 0.5) * 0.6, score)

    score += np.where(
        (df["volume_ratio"] > 1.1) & (df["obv_z"] > 0),
        0.06,
        np.where((df["volume_ratio"] > 1.1) & (df["obv_z"] < 0), -0.06, 0.0),
    )

    # 4. Low Volatility Filter (Force output to HOLD in flat markets)
    score = np.where(df["volatility_24h"] < 0.0005, 0.5, score)

    # 5. High Volatility Stability (Reduce score inflation)
    score = np.where(df["volatility_24h"] > 0.02, 0.5 + (score - 0.5) * 0.7, score)
    score = np.where(df["atr_ratio"] > 0.03, 0.5 + (score - 0.5) * 0.8, score)
    
    score = np.clip(score, 0.0, 1.0)
    return score


def _evaluate_technical_pipeline(dataset: pd.DataFrame, threshold: float) -> Dict[str, object]:
    """Strict chronological evaluation of technical indicators to prevent forward leakage."""
    times = pd.to_datetime(dataset["timestamp"], utc=True)
    latest = times.max()
    test_start = latest - pd.Timedelta(days=TEST_DAYS)
    val_start = test_start - pd.Timedelta(days=30)
    train_start = val_start - pd.Timedelta(days=TRAIN_DAYS)
    
    gap = pd.Timedelta(hours=4) # LABEL_HORIZON_STEPS
    
    train_df = dataset[(times >= train_start) & (times <= val_start - gap)].copy()
    val_df = dataset[(times >= val_start) & (times <= test_start - gap)].copy()
    test_df = dataset[times >= test_start].copy()
    
    technical_train = _compute_technical_return(train_df, threshold)
    technical_val = _compute_technical_return(val_df, threshold)
    technical_test = _compute_technical_return(test_df, threshold)
    
    m_train = _metrics_block(train_df["target_label"].astype(int), technical_train, "technical_train", train_start, val_start - gap)
    m_val = _metrics_block(val_df["target_label"].astype(int), technical_val, "technical_val", val_start, test_start - gap)
    m_test = _metrics_block(test_df["target_label"].astype(int), technical_test, "technical_test", test_start, latest)
    
    logger.info("Technical Pipeline Train Metrics: %s", json.dumps({k: v for k, v in m_train.items() if k in ["accuracy_percent", "hit_rate_percent"]}, default=str))
    logger.info("Technical Pipeline Validation Metrics: %s", json.dumps({k: v for k, v in m_val.items() if k in ["accuracy_percent", "hit_rate_percent"]}, default=str))
    logger.info("Technical Pipeline Test Metrics: %s", json.dumps({k: v for k, v in m_test.items() if k in ["accuracy_percent", "hit_rate_percent"]}, default=str))
    return {"train": m_train, "val": m_val, "test": m_test}


def retrain_models(mode="BACKTEST") -> Dict[str, object]:
    assert mode == "BACKTEST", "retrain_models is exclusively for BACKTEST mode."
    logging.basicConfig(level=logging.INFO)
    symbols = _flatten_symbols()
    dataset = load_postgres_training_frame(symbols, threshold=THRESHOLD)
    technical_metrics = _evaluate_technical_pipeline(dataset, THRESHOLD)
    train_df, test_df, train_start, test_start = _split_train_test(dataset)
    X_train, X_test, scaler, fill_values = _prepare_features(train_df, test_df, FEATURE_COLUMNS)
    y_train = train_df["target_label"].astype(int)
    y_test = test_df["target_label"].astype(int)
    actual_labels = np.where(y_test == 1, 1, np.where(y_test == 0, 0, 2))  # Ensure valid class integers

    # --- FEATURE SELECTION LOOP ---
    xgb_fs, _, _ = _select_model("xgboost", X_train, y_train)
    # Extract importances (handling calibration CV wrappers)
    importances = xgb_fs.calibrated_classifiers_[0].estimator.feature_importances_
    
    selected_features = [f for f, imp in zip(FEATURE_COLUMNS, importances) if imp > 0.01]
    if not selected_features:
        selected_features = FEATURE_COLUMNS  # Fallback
    logger.info("Selected %d features from %d based on >0.01 importance.", len(selected_features), len(FEATURE_COLUMNS))
    
    # Reload matrices with only selected features
    X_train, X_test, scaler, fill_values = _prepare_features(train_df, test_df, selected_features)
    
    # --- TRAINING FINAL ---
    extra_trees, extra_params, extra_cv = _select_model("extra_trees", X_train, y_train)
    lightgbm, lightgbm_params, lightgbm_cv = _select_model("lightgbm", X_train, y_train)
    xgboost, xgboost_params, xgboost_cv = _select_model("xgboost", X_train, y_train)

    # TEST EVALUATION
    def _extract_prob(model_obj, X):
        probas = np.array([c.predict_proba(X) for c in model_obj.calibrated_classifiers_]).mean(axis=0)
        return 0.5 + (probas[:, 1] - probas[:, 0]) / 2.0
        
    extra_prob = _extract_prob(extra_trees, X_test)
    lightgbm_prob = _extract_prob(lightgbm, X_test)
    xgboost_prob = _extract_prob(xgboost, X_test)

    weighted_score = (
        ENSEMBLE_WEIGHTS["extra_trees"] * extra_prob
        + ENSEMBLE_WEIGHTS["lightgbm"] * lightgbm_prob
        + ENSEMBLE_WEIGHTS["xgboost"] * xgboost_prob
    )
    ensemble_prob_score = np.clip(0.5 + (weighted_score - 0.5) * 1.5, 0.4, 0.6)
    
    technical_prob = _compute_technical_return(test_df, THRESHOLD)
    technical_prob = np.clip(technical_prob, 0.4, 0.6)
    
    filled_count = test_df["sentiment_count"].ffill(limit=48).fillna(0.0)
    sentiment_strength = (
        test_df["sentiment_strength"].ffill(limit=48).fillna(0.0)
        * np.log1p(filled_count.clip(lower=0.0))
    )
    scaled_sentiment = (sentiment_strength * 7.5).clip(-2.0, 2.0)
    sentiment_score = 0.5 + 0.25 * np.tanh(scaled_sentiment)
    
    # Z-Score Normalization for Sentiment Distribution
    sentiment_score = np.where(np.abs(sentiment_score - 0.5) < 0.05, 0.5, sentiment_score)
    mean_val = sentiment_score.mean()
    std_val = sentiment_score.std() if hasattr(sentiment_score, "std") else np.std(sentiment_score)
    sentiment_score = sentiment_score - mean_val
    sentiment_score = sentiment_score / (std_val + 1e-6)
    sentiment_score = 0.5 + 0.1 * sentiment_score
    
    # Minimum Activity Filter
    sentiment_score = np.where(
        test_df["sentiment_count"].fillna(0.0) < 2,
        0.5,
        sentiment_score
    )
    sentiment_prob = np.clip(sentiment_score, 0.35, 0.65)
    
    print("\n--- Sentiment Score Validation ---")
    print(pd.Series(sentiment_score).describe())
    print("----------------------------------\n")
    
    latest_timestamp = pd.to_datetime(test_df["timestamp"], utc=True).max()
    
    dynamic_weights = {
        "technical": DECISION_WEIGHTS["technical"],
        "sentiment": DECISION_WEIGHTS["sentiment"],
        "ensemble": DECISION_WEIGHTS["ensemble"]
    }
        
    overall_prob = (
        dynamic_weights["technical"] * technical_prob
        + dynamic_weights["sentiment"] * sentiment_prob
        + dynamic_weights["ensemble"] * ensemble_prob_score
    ) / sum(dynamic_weights.values())
    overall_prob = np.where(np.abs(overall_prob - 0.5) < 0.04, 0.5, overall_prob)
    overall_prob = np.clip(overall_prob, 0.4, 0.6)
    
    # Apply 4-hour chronological gating before computing metrics
    last_eval_time = {}
    valid_indices = []
    times = pd.to_datetime(test_df["timestamp"], utc=True)
    symbols = test_df["symbol"].values
    
    for i in range(len(test_df)):
        sym = str(symbols[i])
        ts = times.iloc[i]
        if sym not in last_eval_time or (ts - last_eval_time[sym]) >= pd.Timedelta(hours=4):
            valid_indices.append(i)
            last_eval_time[sym] = ts
            
    bt_actual = actual_labels[valid_indices]
    bt_technical = technical_prob[valid_indices]
    bt_sentiment = sentiment_prob[valid_indices]
    bt_ensemble = ensemble_prob_score[valid_indices]
    bt_overall = overall_prob[valid_indices]

    metrics = {
        "technical_model": _metrics_block(bt_actual, bt_technical, "technical_model", test_start, latest_timestamp),
        "sentiment_model": _metrics_block(bt_actual, bt_sentiment, "sentiment_model", test_start, latest_timestamp),
        "ensemble_model": _metrics_block(bt_actual, bt_ensemble, "ensemble_model", test_start, latest_timestamp),
        "overall_system": _metrics_block(bt_actual, bt_overall, "overall_system", test_start, latest_timestamp),
    }
    
    from core.database import save_backtest_predictions_batch
    store_technical_indicators = True
    
    if store_technical_indicators:
        df = test_df.copy()
        
        # 1. Force Update DataFrame Before Insert
        df["technical_score"] = technical_prob
        df["sentiment_score"] = sentiment_prob
        df["ensemble_score"] = ensemble_prob_score
        df["overall_score"] = overall_prob

        # 2. Compute Final Predictions
        final_signal = np.where(overall_prob > 0.52, 1, np.where(overall_prob < 0.48, 0, -1))
        df["technical_signal"] = np.where(technical_prob > 0.52, 1, np.where(technical_prob < 0.48, 0, -1))
        df["sentiment_signal"] = np.where(sentiment_prob > 0.54, 1, np.where(sentiment_prob < 0.46, 0, -1))
        df["ensemble_signal"] = np.where(ensemble_prob_score > 0.52, 1, np.where(ensemble_prob_score < 0.48, 0, -1))
        df["final_signal"] = final_signal

        def num_to_str(s):
            return np.where(s == 1, "BUY", np.where(s == 0, "SELL", "HOLD"))
            
        df["technical_prediction"] = num_to_str(df["technical_signal"])
        df["sentiment_prediction"] = num_to_str(df["sentiment_signal"])
        df["ensemble_prediction"] = num_to_str(df["ensemble_signal"])
        df["final_prediction"] = num_to_str(df["final_signal"])

        # 3. Add Actual vs Predicted Comparison
        actual = df["target_label"].astype(int)
        
        # 4. Populate Correctness Columns
        df["technical_correct"] = np.where(df["technical_signal"] == actual, True, False).astype(object)
        df["sentiment_correct"] = np.where(df["sentiment_signal"] == actual, True, False).astype(object)
        df["ensemble_correct"] = np.where(df["ensemble_signal"] == actual, True, False).astype(object)
        df["overall_correct"] = np.where(df["final_signal"] == actual, True, False).astype(object)
        
        # 5. Handle HOLD Properly
        df.loc[df["technical_signal"] == -1, "technical_correct"] = None
        df.loc[df["sentiment_signal"] == -1, "sentiment_correct"] = None
        df.loc[df["ensemble_signal"] == -1, "ensemble_correct"] = None
        df.loc[df["final_signal"] == -1, "overall_correct"] = None
        
        # 7. Add Debug Before Insert
        print("\n--- Pre-Insert Debug DataFrame ---")
        print(df[[
            "technical_score",
            "sentiment_score",
            "ensemble_score",
            "overall_score",
            "technical_correct",
            "sentiment_correct"
        ]].head())
        print("----------------------------------\n")
        
        # 4-hour chronological gating was hoisted to ensure metrics sync
        f_df = df.iloc[valid_indices].copy()
        
        f_df["prediction_time"] = f_df["timestamp"]
        f_df["time_rounded"] = f_df["timestamp"]
        f_df["target_time"] = f_df["timestamp"] + pd.Timedelta(hours=4)
        f_df["horizon_minutes"] = 240
        f_df["entry_price"] = f_df["close"].astype(float)
        f_df["actual_price"] = f_df.get("target_price", f_df["close"]).fillna(f_df["close"]).astype(float)
        
        f_df["technical_predicted_return"] = (f_df["technical_score"] - 0.5) * 0.02
        f_df["sentiment_predicted_return"] = (f_df["sentiment_score"] - 0.5) * 0.02
        f_df["ensemble_predicted_return"] = (f_df["ensemble_score"] - 0.5) * 0.02
        f_df["overall_predicted_return"] = (f_df["overall_score"] - 0.5) * 0.02
        
        f_df["actual_return"] = (f_df["actual_price"] - f_df["entry_price"]) / (f_df["entry_price"] + 1e-6)
        f_df["confidence"] = np.round(np.abs(f_df["overall_score"] - 0.5) * 2, 4)
        
        strong_mask = np.abs(f_df["overall_score"] - 0.5) > 0.15
        f_df["signal_strength"] = np.where(strong_mask, "STRONG " + f_df["final_prediction"], f_df["final_prediction"])
        f_df["evaluated"] = f_df["final_prediction"] != "HOLD"
        f_df["created_at"] = pd.Timestamp.utcnow()
        
        required_cols = [
            "symbol", "prediction_time", "time_rounded", "target_time", "horizon_minutes",
            "entry_price", "actual_price", "technical_score", "sentiment_score", "ensemble_score",
            "overall_score", "technical_prediction", "sentiment_prediction", "ensemble_prediction",
            "final_prediction", "technical_predicted_return", "sentiment_predicted_return",
            "ensemble_predicted_return", "overall_predicted_return", "actual_return",
            "confidence", "signal_strength", "evaluated", "created_at",
            "rsi", "macd", "sma_20", "sma_50", "ema_20", "ema_50", "atr",
            "technical_correct", "sentiment_correct", "ensemble_correct", "overall_correct"
        ]
        
        # 6. Ensure Insert Uses UPDATED DataFrame
        records = f_df[required_cols].replace({np.nan: None}).to_dict("records")
        if records:
            save_backtest_predictions_batch(records)
            
    save_model_accuracy(metrics)
    _save_artifacts(extra_trees, lightgbm, xgboost, scaler, fill_values, selected_features, dynamic_weights)

    summary = {
        "training_window": {"from": train_start.isoformat(), "to": test_start.isoformat()},
        "testing_window": {"from": test_start.isoformat(), "to": latest_timestamp.isoformat()},
        "threshold": THRESHOLD,
        "feature_columns": selected_features,
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "decision_weights": dynamic_weights,
        "selected_params": {
            "extra_trees": extra_params,
            "lightgbm": lightgbm_params,
            "xgboost": xgboost_params,
        },
        "cv_results": extra_cv + lightgbm_cv + xgboost_cv,
        "metrics": metrics,
        "technical_isolated_evaluation": technical_metrics,
    }
    with open(TRAINING_SUMMARY_PATH, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)

    logger.info("Retraining finished. Summary written to %s", TRAINING_SUMMARY_PATH)
    logger.info("Metrics: %s", json.dumps(metrics, indent=2, default=str))
    return summary


if __name__ == "__main__":
    retrain_models()
