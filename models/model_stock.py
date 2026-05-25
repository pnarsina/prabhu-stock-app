"""
Model 1: Historical + minute data + fundamentals + breakout indicators.
Price path is driven by **recent daily returns** (pct change), not raw price levels:
drift/vol from return windows; predicted prices are still absolute levels vs last close.
"""
from typing import Any, Dict, List, Optional

import pandas as pd

from data.returns import pct_return_1d


def predict_stock(
    historical: pd.DataFrame,
    minute: pd.DataFrame,
    fundamentals: Dict[str, Any],
    indicators: Dict[str, pd.Series],
    forecast_days: int = 10,
) -> Dict[str, Any]:
    """
    Returns {
        "daily_forecast": [{"day": 1, "predicted_price": X, "p_reaching": Y}, ...],
        "source": "model_stock"
    }.
    Uses drift from recent returns + volatility for price path; RSI/trend for p_reaching.
    """
    daily_forecast: List[Dict[str, Any]] = []
    last_close = None
    daily_drift = 0.0
    daily_vol = 0.01
    p_reaching_base = 0.5
    last_return_1d_pct: Optional[float] = None

    if historical is not None and not historical.empty and "Close" in historical.columns:
        close = historical["Close"].astype(float)
        last_close = float(close.iloc[-1])
        last_return_1d_pct = pct_return_1d(close)
        if len(close) >= 25:
            returns = close.pct_change().dropna()
            if len(returns) >= 20:
                daily_drift = float(returns.iloc[-20:].mean())
                vol = returns.iloc[-20:].std()
                daily_vol = float(vol) if pd.notna(vol) and vol > 0 else 0.01
            # Trend from **returns** of rolling means (relative move), not level diff
            r5 = close.pct_change(periods=5).iloc[-1] if len(close) >= 6 else None
            r20 = close.pct_change(periods=20).iloc[-1] if len(close) >= 21 else None
            if r5 is not None and pd.notna(r5) and r20 is not None and pd.notna(r20):
                trend = float(r5) - float(r20) * 0.25
                p_reaching_base = 0.5 + min(0.35, max(-0.35, trend * 8.0))
            else:
                recent = close.iloc[-5:].mean()
                older = close.iloc[-25:-5].mean()
                if older and older > 0:
                    trend = (recent - older) / older
                    p_reaching_base = 0.5 + min(0.35, max(-0.35, trend * 2))
        if indicators and "rsi" in indicators:
            rsi_series = indicators["rsi"]
            if isinstance(rsi_series, pd.Series) and rsi_series.last_valid_index() is not None:
                last_rsi = rsi_series.dropna().iloc[-1]
                if last_rsi < 30:
                    p_reaching_base = min(0.75, p_reaching_base + 0.1)
                elif last_rsi > 70:
                    p_reaching_base = max(0.25, p_reaching_base - 0.1)

    if last_close is None:
        last_close = 0.0

    # Cap drift to avoid extreme paths
    daily_drift = max(-0.02, min(0.02, daily_drift))
    daily_vol = max(0.005, min(0.05, daily_vol))

    for d in range(1, forecast_days + 1):
        # Predicted price: compound drift (or geometric random walk mean)
        pred_price = last_close * ((1 + daily_drift) ** d)
        # p_reaching = P(actual close >= predicted_price)
        # Approx: if pred = E[close], then P(close >= pred) ≈ 0.5 for symmetric dist.
        # Adjust by trend: upward trend -> slightly higher p when pred > last_close
        if pred_price >= last_close:
            p_reach = min(0.9, p_reaching_base + 0.05)
        else:
            p_reach = max(0.1, p_reaching_base - 0.05)
        daily_forecast.append({
            "day": d,
            "predicted_price": round(float(pred_price), 4),
            "p_reaching": round(float(p_reach), 4),
        })

    return {
        "daily_forecast": daily_forecast,
        "source": "model_stock",
        "last_return_1d_pct": round(last_return_1d_pct, 4) if last_return_1d_pct is not None else None,
        "daily_drift_from_returns": round(daily_drift, 6),
        "daily_vol_from_returns": round(daily_vol, 6),
    }
