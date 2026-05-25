"""
Weighted fusion of four model outputs. Each model returns per-day predicted_price and p_reaching.
Fusion combines them with normalized weights; also derives p_up/p_down from day 10 for backward compat.
"""
from typing import Dict, List

MODEL_KEYS = [
    "model_stock",
    "model_macro",
    "model_options_futures",
    "model_social",
    "model_tft",
    "model_fingpt",
]


def fuse_predictions(
    predictions: Dict[str, Dict],
    weights: Dict[str, float],
    forecast_days: int = 10,
    last_close: float = 0.0,
) -> Dict:
    """
    predictions: each value has "daily_forecast": [{day, predicted_price, p_reaching}, ...]
    weights: normalized to sum 1
    Returns: {
        "daily_forecast": [...],
        "p_up": float, "p_down": float,  # from day 10 for backward compat
        "per_model": {...},
        "weights_used": {...}
    }
    """
    total = sum(weights.get(k, 0) for k in MODEL_KEYS)
    if total <= 0:
        total = 1.0
    w = {k: weights.get(k, 0) / total for k in MODEL_KEYS}

    fused_daily: List[Dict] = []
    per_model = {}

    for day in range(1, forecast_days + 1):
        price_sum = 0.0
        price_wt = 0.0
        p_reach_sum = 0.0
        p_reach_wt = 0.0

        for key in MODEL_KEYS:
            pred = predictions.get(key) or {}
            daily = pred.get("daily_forecast") or []
            day_entry = next((x for x in daily if x.get("day") == day), None)
            if day_entry is None:
                continue
            pw = day_entry.get("predicted_price")
            pr = day_entry.get("p_reaching")
            if pw is not None:
                price_sum += w[key] * float(pw)
                price_wt += w[key]
            if pr is not None:
                p_reach_sum += w[key] * float(pr)
                p_reach_wt += w[key]

        if price_wt > 0:
            fused_price = price_sum / price_wt
        else:
            fused_price = last_close
        if p_reach_wt > 0:
            fused_p_reach = p_reach_sum / p_reach_wt
        else:
            fused_p_reach = 0.5

        fused_daily.append({
            "day": day,
            "predicted_price": round(fused_price, 4),
            "p_reaching": round(fused_p_reach, 4),
        })

        # Store per-model for day (optional; we'll store last-day summary)
        if day == forecast_days:
            for key in MODEL_KEYS:
                pred = predictions.get(key) or {}
                daily = pred.get("daily_forecast") or []
                de = next((x for x in daily if x.get("day") == day), None)
                if de:
                    per_model[key] = {
                        "predicted_price": de.get("predicted_price"),
                        "p_reaching": de.get("p_reaching"),
                    }

    # Derive p_up, p_down from day 10 for backward compat with comparison logic
    day10 = fused_daily[-1] if fused_daily else {}
    pred10 = day10.get("predicted_price") or last_close
    p_reach10 = day10.get("p_reaching") or 0.5
    if pred10 >= last_close:
        p_up = p_reach10
        p_down = 1.0 - p_reach10
    else:
        p_up = 1.0 - p_reach10
        p_down = p_reach10

    s = p_up + p_down
    if s > 0:
        p_up, p_down = p_up / s, p_down / s
    else:
        p_up, p_down = 0.5, 0.5

    return {
        "daily_forecast": fused_daily,
        "p_up": round(p_up, 4),
        "p_down": round(p_down, 4),
        "per_model": per_model,
        "weights_used": w,
        "forecast_days": forecast_days,
    }
