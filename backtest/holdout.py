"""
Single-ticker holdout backtest: train on history excluding the last N trading days,
fuse model forecasts, compare to realized closes in the holdout window.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from config import FORECAST_DAYS
from data.indicators import compute_indicators
from data.macro import get_macro_indicators
from models.fusion import fuse_predictions
from models.model_fingpt import predict_fingpt
from models.model_macro import predict_macro
from models.model_options_futures import predict_options_futures
from models.model_social import predict_social
from models.model_stock import predict_stock
from models.model_tft import predict_tft

from backtest.calibrate import _neutral_social, _options_proxy_asof


def run_holdout_fusion(
    hist: pd.DataFrame,
    weights: Dict[str, float],
    forecast_days: int = FORECAST_DAYS,
    min_train_rows: int = 55,
) -> Optional[Dict[str, Any]]:
    """
    Hold back the last ``forecast_days`` trading rows; predict from the prior train slice.

    Macro is as-of the train end date; social is neutral; options use the calibration proxy
    (no historical option chain). Returns None if history is too short.
    """
    if hist is None or hist.empty or "Close" not in hist.columns:
        return None

    df = hist.sort_index().copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)

    n = int(forecast_days)
    if len(df) < min_train_rows + n:
        return None

    train = df.iloc[:-n]
    holdout = df.iloc[-n:]
    as_of = pd.Timestamp(train.index[-1]).normalize()
    anchor_close = float(train["Close"].iloc[-1])

    indicators = compute_indicators(train)
    minute_empty = pd.DataFrame()
    fund_empty: Dict[str, Any] = {}
    macro = get_macro_indicators(as_of_date=as_of)
    opts = _options_proxy_asof(train, as_of)
    social = _neutral_social()

    pred_stock = predict_stock(train, minute_empty, fund_empty, indicators, n)
    pred_macro = predict_macro(macro, n, last_close=anchor_close)
    pred_opts = predict_options_futures(opts, n, last_close=anchor_close)
    pred_social = predict_social(social, n, last_close=anchor_close)
    pred_tft = predict_tft(train, macro, opts, n, last_close=anchor_close)
    pred_fingpt = predict_fingpt("", social, n, last_close=anchor_close)

    predictions = {
        "model_stock": pred_stock,
        "model_macro": pred_macro,
        "model_options_futures": pred_opts,
        "model_social": pred_social,
        "model_tft": pred_tft,
        "model_fingpt": pred_fingpt,
    }
    fused = fuse_predictions(predictions, weights, n, last_close=anchor_close)
    fused_by_day = {
        int(r["day"]): float(r["predicted_price"])
        for r in (fused.get("daily_forecast") or [])
        if r.get("day") is not None and r.get("predicted_price") is not None
    }

    rows: List[Dict[str, Any]] = []
    actuals: List[float] = []
    preds: List[float] = []
    for i, (dt, row) in enumerate(holdout.iterrows()):
        day = i + 1
        actual = float(row["Close"])
        pred = fused_by_day.get(day)
        if pred is None:
            continue
        actuals.append(actual)
        preds.append(pred)
        rows.append({
            "date": pd.Timestamp(dt).strftime("%Y-%m-%d"),
            "day": day,
            "actual_close": round(actual, 4),
            "predicted_close": round(pred, 4),
            "error": round(pred - actual, 4),
            "error_pct": round((pred - actual) / actual * 100.0, 2) if actual else None,
        })

    if not rows:
        return None

    err = [p - a for p, a in zip(preds, actuals)]
    mae = sum(abs(e) for e in err) / len(err)
    rmse = (sum(e * e for e in err) / len(err)) ** 0.5
    mape = (
        sum(abs(e) / a for e, a in zip(err, actuals) if a > 0) / len(err) * 100.0
    )
    pred_dir_up = preds[-1] > anchor_close
    actual_dir_up = actuals[-1] > anchor_close
    direction_correct = pred_dir_up == actual_dir_up

    return {
        "as_of_date": as_of.strftime("%Y-%m-%d"),
        "anchor_close": anchor_close,
        "holdout_start": rows[0]["date"],
        "holdout_end": rows[-1]["date"],
        "rows": rows,
        "metrics": {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape_pct": round(mape, 2),
            "direction_correct": direction_correct,
            "pred_day_n_close": round(preds[-1], 4),
            "actual_day_n_close": round(actuals[-1], 4),
        },
        "fused": fused,
        "predictions": predictions,
    }
