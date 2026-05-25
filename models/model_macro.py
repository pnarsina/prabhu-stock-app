"""
Model 2: Broad market / macro regime → short-horizon price path and P(reaching).

Uses only scalar indicators from ``get_macro_indicators`` (no per-ticker macro fit).
This is an interpretable baseline; replace with trained ML on aligned panels when ready.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _macro_regime_score(m: Dict[str, Any]) -> float:
    """
    Score in roughly [-1, 1]: positive = tailwind for risk / upside over the window.
    """
    s = 0.0

    spy = m.get("spy_20d_return_pct")
    if spy is not None and not (isinstance(spy, float) and math.isnan(spy)):
        s += _clamp(spy / 8.0, -1.0, 1.0) * 0.35

    vix = m.get("vix")
    if vix is not None and not (isinstance(vix, float) and math.isnan(vix)):
        if vix >= 30:
            s -= 0.22
        elif vix >= 22:
            s -= 0.08 * (vix - 22) / 8.0
        elif vix <= 14:
            s += 0.06

    yc = m.get("yield_curve_10y2y")
    if yc is not None and not (isinstance(yc, float) and math.isnan(yc)):
        if yc < 0:
            s -= 0.18 * min(1.0, abs(yc) / 1.0)
        elif yc > 0.8:
            s += 0.06

    cpi = m.get("cpi_yoy_pct")
    if cpi is not None and not (isinstance(cpi, float) and math.isnan(cpi)):
        if cpi > 5.0:
            s -= 0.12 * min(1.0, (cpi - 5.0) / 3.0)
        elif cpi < 2.0:
            s += 0.04

    un = m.get("unemployment_rate")
    if un is not None and not (isinstance(un, float) and math.isnan(un)):
        if un > 6.0:
            s -= 0.1 * min(1.0, (un - 6.0) / 2.0)
        elif un < 4.0:
            s += 0.05

    ff = m.get("fed_funds_rate")
    if ff is not None and not (isinstance(ff, float) and math.isnan(ff)):
        if ff > 5.5:
            s -= 0.06 * min(1.0, (ff - 5.5) / 2.0)

    return _clamp(s, -0.85, 0.85)


def predict_macro(
    macro_indicators: Dict[str, Any],
    forecast_days: int = 10,
    last_close: float = 0.0,
) -> Dict[str, Any]:
    """
    Map macro regime to a small drift path (vs last_close) and P(reaching) per day.
    """
    score = _macro_regime_score(macro_indicators or {})
    # ~0.02% to ~0.25% daily drift at extremes; cap for fusion stability
    daily_drift = _clamp(score * 0.0022, -0.0025, 0.0025)
    p_base = _clamp(0.5 + score * 0.22, 0.32, 0.68)

    daily_forecast: List[Dict[str, Any]] = []
    lc = float(last_close) if last_close and last_close > 0 else 0.0
    if lc <= 0:
        lc = 0.0

    for d in range(1, forecast_days + 1):
        if lc > 0:
            pred_price = lc * ((1.0 + daily_drift) ** d)
        else:
            pred_price = 0.0
        if pred_price >= lc and lc > 0:
            p_reach = min(0.9, p_base + 0.04)
        else:
            p_reach = max(0.1, p_base - 0.04) if lc > 0 else 0.5
        daily_forecast.append({
            "day": d,
            "predicted_price": round(float(pred_price), 4),
            "p_reaching": round(float(p_reach), 4),
        })

    return {
        "daily_forecast": daily_forecast,
        "source": "model_macro",
        "macro_regime_score": round(score, 4),
        "daily_drift": round(daily_drift, 6),
        "note": "Heuristic macro regime model; wire ML when you have labeled macro+equity panels.",
    }
