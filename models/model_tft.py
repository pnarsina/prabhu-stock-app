"""
Model: Temporal Fusion Transformer (TFT) style head.

- If ``artifacts/tft/tft_params.json`` exists, uses stored daily_drift / p_base.
- Else uses a **return-driven** heuristic (vol + momentum + macro/options context)
  compatible with the same ``daily_forecast`` contract as other models.
- Optional ``pytorch_forecasting`` / Lightning checkpoints can be wired later by
  dropping params from a trained export into ``tft_params.json``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from data.returns import pct_return_1d


def _artifact_path() -> Path:
    return Path(__file__).resolve().parent.parent / "artifacts" / "tft" / "tft_params.json"


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _load_artifact() -> Optional[Dict[str, Any]]:
    p = _artifact_path()
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _heuristic_drift_p(
    historical: pd.DataFrame,
    macro: Dict[str, Any],
    options_futures: Dict[str, Any],
) -> tuple[float, float]:
    """(daily_drift, p_reaching_base) from returns + context."""
    daily_drift = 0.0
    vol = 0.012
    if historical is not None and not historical.empty and "Close" in historical.columns:
        close = historical["Close"].astype(float)
        rets = close.pct_change().dropna()
        if len(rets) >= 20:
            daily_drift = float(rets.iloc[-20:].mean())
            sd = rets.iloc[-20:].std()
            vol = float(sd) if pd.notna(sd) and sd > 0 else vol
        r1 = pct_return_1d(close)
        if r1 is not None:
            daily_drift = daily_drift * 0.65 + (r1 / 100.0) * 0.35

    spy = macro.get("spy_20d_return_pct") if macro else None
    if spy is not None and not (isinstance(spy, float) and math.isnan(spy)):
        daily_drift += _clamp(float(spy) / 100.0 / 80.0, -0.0008, 0.0008)

    o = options_futures or {}
    ur = o.get("underlying_return_1d_pct")
    if ur is not None:
        try:
            daily_drift += _clamp(float(ur) / 100.0 / 50.0, -0.001, 0.001)
        except (TypeError, ValueError):
            pass

    daily_drift = _clamp(daily_drift, -0.018, 0.018)
    # Higher vol → lower conviction around 0.5
    p_base = _clamp(0.52 - min(0.12, vol * 2.2), 0.35, 0.65)
    return daily_drift, p_base


def predict_tft(
    historical: pd.DataFrame,
    macro: Dict[str, Any],
    options_futures: Dict[str, Any],
    forecast_days: int = 10,
    last_close: float = 0.0,
) -> Dict[str, Any]:
    lc = float(last_close) if last_close and last_close > 0 else 0.0
    art = _load_artifact()
    source_tag = "model_tft"

    if art and isinstance(art, dict):
        daily_drift = float(art.get("daily_drift", 0.0))
        p_base = float(art.get("p_reaching_base", art.get("p_base", 0.5)))
        source_tag = "model_tft_artifact"
    else:
        daily_drift, p_base = _heuristic_drift_p(historical, macro or {}, options_futures or {})

    daily_drift = _clamp(daily_drift, -0.02, 0.02)
    p_base = _clamp(p_base, 0.28, 0.72)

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

    note = (
        "TFT head: using tft_params.json artifact."
        if source_tag == "model_tft_artifact"
        else "TFT head: return-driven heuristic (install train pipeline + write tft_params.json for custom fit)."
    )

    return {
        "daily_forecast": daily_forecast,
        "source": source_tag,
        "daily_drift": round(daily_drift, 6),
        "p_reaching_base": round(p_base, 4),
        "note": note,
    }
