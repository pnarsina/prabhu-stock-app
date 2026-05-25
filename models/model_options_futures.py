"""
Model 3: Options surface + listed/index futures context → drift and P(reaching).

Heuristic baseline from chain-level sentiment (PCR, skew, ATM IV) and short-horizon
ES=F return when options are thin. Replace with calibrated ML when you have labels.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from config import SHORT_INTEREST_ENABLED


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _fin(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
        if math.isnan(v):
            return None
        return v
    except (TypeError, ValueError):
        return None


def _options_futures_score(o: Dict[str, Any]) -> float:
    """
    Roughly [-1, 1]: positive = options/futures tone supportive of upside vs last close.
    """
    s = 0.0

    if o.get("options_available"):
        pcr = _fin(o.get("put_call_volume_ratio"))
        if pcr is not None:
            # Elevated put volume vs calls → defensive; depressed → risk-on (mild)
            if pcr > 1.15:
                s -= _clamp((pcr - 1.0) * 0.35, 0.0, 0.22)
            elif pcr < 0.75:
                s += _clamp((1.0 - pcr) * 0.25, 0.0, 0.12)

        skew = _fin(o.get("iv_skew_put_minus_call"))
        if skew is not None:
            if skew > 0.04:
                s -= _clamp((skew - 0.02) * 3.0, 0.0, 0.18)
            elif skew < -0.02:
                s += 0.06

        iv = _fin(o.get("atm_implied_volatility"))
        if iv is not None:
            if iv > 0.55:
                s -= 0.08
            elif iv < 0.18:
                s += 0.04

    ur1 = _fin(o.get("underlying_return_1d_pct"))
    if ur1 is not None:
        s += _clamp(ur1 / 3.0, -1.0, 1.0) * 0.18

    fut = o.get("listed_future") or {}
    r1f = _fin(fut.get("return_1d_pct"))
    r5f = _fin(fut.get("return_5d_pct"))
    if r1f is not None:
        s += _clamp(r1f / 3.0, -1.0, 1.0) * 0.12
    elif r5f is not None:
        s += _clamp(r5f / 12.0, -1.0, 1.0) * 0.2

    es = o.get("equity_index_future_proxy") or {}
    er1 = _fin(es.get("return_1d_pct"))
    er5 = _fin(es.get("return_5d_pct"))
    if er1 is not None:
        w_es = 0.12 if o.get("options_available") else 0.18
        s += _clamp(er1 / 2.5, -1.0, 1.0) * w_es
    elif er5 is not None and not o.get("options_available"):
        s += _clamp(er5 / 10.0, -1.0, 1.0) * 0.15
    elif er5 is not None:
        s += _clamp(er5 / 15.0, -1.0, 1.0) * 0.08

    if SHORT_INTEREST_ENABLED:
        si = o.get("short_interest") or {}
        dtc = _fin(si.get("days_to_cover"))
        spct = _fin(si.get("short_interest_pct_float"))
        if dtc is not None and dtc > 5:
            s += _clamp((dtc - 5.0) / 15.0, 0.0, 1.0) * 0.08
        if spct is not None and spct > 10:
            s += _clamp((spct - 10.0) / 25.0, 0.0, 1.0) * 0.06

    return _clamp(s, -0.85, 0.85)


def predict_options_futures(
    options_futures: Dict[str, Any],
    forecast_days: int = 10,
    last_close: float = 0.0,
) -> Dict[str, Any]:
    o = options_futures or {}
    score = _options_futures_score(o)
    daily_drift = _clamp(score * 0.0020, -0.0025, 0.0025)
    unc = 0.0
    if SHORT_INTEREST_ENABLED:
        si = o.get("short_interest") or {}
        dtc = _fin(si.get("days_to_cover"))
        spct = _fin(si.get("short_interest_pct_float"))
        if dtc is not None and dtc > 8:
            unc += _clamp((dtc - 8.0) / 25.0, 0.0, 0.12) * 0.35
        if spct is not None and spct > 15:
            unc += _clamp((spct - 15.0) / 30.0, 0.0, 0.12) * 0.25
    p_base = _clamp(0.5 + score * 0.2 - unc, 0.28, 0.72)

    lc = float(last_close) if last_close and last_close > 0 else 0.0
    daily_forecast: List[Dict[str, Any]] = []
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
        "source": "model_options_futures",
        "options_futures_score": round(score, 4),
        "daily_drift": round(daily_drift, 6),
        "note": "Heuristic options/futures model; train on chain features + realized returns when ready.",
    }
