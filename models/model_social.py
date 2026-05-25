"""
Model 4: Social media (Reddit, X) sentiment.
Biases per-day price and p_reaching using combined_score from data.social (-1..1).
"""
from typing import Any, Dict, List


def predict_social(
    social_sentiment: Dict[str, Any],
    forecast_days: int = 10,
    last_close: float = 0.0,
) -> Dict[str, Any]:
    """
    Heuristic: small drift from sentiment (stronger toward day 10); p_reaching shifts with sentiment.
    combined_score in [-1, 1] from VADER-weighted social text.
    """
    s = social_sentiment.get("combined_score")
    if s is None:
        s = 0.0
    try:
        s = float(s)
    except (TypeError, ValueError):
        s = 0.0
    s = max(-1.0, min(1.0, s))

    # Max ~0.6% per day cumulative tilt at |s|=1 (mild signal)
    drift_factor = 0.006 * s
    # p_reaching base 0.5, shift up to ~0.2 with sentiment
    p_shift = 0.2 * s

    daily_forecast: List[Dict[str, Any]] = []
    for d in range(1, forecast_days + 1):
        t = d / float(forecast_days)
        drift = drift_factor * t * last_close
        pred_price = round(last_close + drift, 4)
        p_reach = 0.5 + p_shift * t
        p_reach = max(0.05, min(0.95, p_reach))
        daily_forecast.append({
            "day": d,
            "predicted_price": pred_price,
            "p_reaching": round(p_reach, 4),
        })

    return {
        "daily_forecast": daily_forecast,
        "source": "model_social",
        "note": f"Heuristic from social combined_score={s:+.3f}.",
    }
