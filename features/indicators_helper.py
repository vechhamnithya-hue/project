import pandas as pd
from typing import Dict

def secondary_indicator_state(frame: pd.DataFrame) -> Dict[str, object]:
    row = frame.iloc[0]
    rsi = float(pd.to_numeric(pd.Series([row.get("rsi", 50.0)]), errors="coerce").fillna(50.0).iloc[0])
    macd = float(pd.to_numeric(pd.Series([row.get("macd", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
    macd_signal = float(pd.to_numeric(pd.Series([row.get("macd_signal", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
    volume_ratio = float(pd.to_numeric(pd.Series([row.get("volume_ratio", 1.0)]), errors="coerce").fillna(1.0).iloc[0])
    volume_spike = float(pd.to_numeric(pd.Series([row.get("volume_spike", volume_ratio - 1.0)]), errors="coerce").fillna(max(volume_ratio - 1.0, 0.0)).iloc[0])
    obv_z = float(pd.to_numeric(pd.Series([row.get("obv_z", 0.0)]), errors="coerce").fillna(0.0).iloc[0])

    votes = []
    reasons = []

    if rsi <= 42:
        votes.append("BUY")
        reasons.append("RSI supports BUY" if "supports" in str(reasons) else "RSI oversold")
    elif rsi >= 58:
        votes.append("SELL")
        reasons.append("RSI supports SELL" if "supports" in str(reasons) else "RSI overbought")

    macd_vote = "BUY" if macd >= macd_signal else "SELL"
    votes.append(macd_vote)
    reasons.append("MACD bullish crossover" if macd_vote == "BUY" else "MACD bearish crossover")

    if volume_spike >= 0.15 or volume_ratio >= 1.15:
        volume_vote = "BUY" if obv_z >= 0 else "SELL"
        votes.append(volume_vote)
        reasons.append(f"Volume spike confirms {volume_vote.lower()}")
    else:
        reasons.append("No meaningful volume spike")

    buy_votes = votes.count("BUY")
    sell_votes = votes.count("SELL")
    conflict = buy_votes > 0 and sell_votes > 0
    if buy_votes > sell_votes:
        bias = "BUY"
    elif sell_votes > buy_votes:
        bias = "SELL"
    else:
        bias = "HOLD"

    return {
        "bias": bias,
        "conflict": conflict,
        "buy_votes": buy_votes,
        "sell_votes": sell_votes,
        "vote_strength": max(buy_votes, sell_votes),
        "volume_spike": round(volume_spike, 4),
        "reasons": reasons,
    }


def normalize_component_weights(weights: Dict[str, float] | None, default_weights: Dict[str, float]) -> Dict[str, float]:
    base = {}
    for name, fallback in default_weights.items():
        raw = fallback
        if isinstance(weights, dict):
            raw = weights.get(name, fallback)
        try:
            base[name] = max(float(raw), 0.0)
        except (TypeError, ValueError):
            base[name] = fallback

    total = sum(base.values())
    if total <= 0:
        total = sum(default_weights.values())
        return {name: weight / total for name, weight in default_weights.items()}
    return {name: weight / total for name, weight in base.items()}
