"""
Store and load fusion weight calibration runs (backtest grid search results).
"""
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from db.schema import get_connection

CREATE_FUSION_WEIGHT_CALIBRATION_SQL = """
CREATE TABLE IF NOT EXISTS fusion_weight_calibration (
    id SERIAL PRIMARY KEY,
    run_date TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    tickers_json TEXT NOT NULL,
    eval_start_date DATE NOT NULL,
    eval_end_date DATE NOT NULL,
    trading_days INTEGER NOT NULL,
    forecast_days INTEGER NOT NULL,
    grid_step DOUBLE PRECISION NOT NULL,
    n_samples INTEGER NOT NULL,
    accuracy DOUBLE PRECISION,
    mean_brier DOUBLE PRECISION,
    model_stock_weight DOUBLE PRECISION NOT NULL,
    model_macro_weight DOUBLE PRECISION NOT NULL,
    model_options_futures_weight DOUBLE PRECISION NOT NULL,
    model_social_weight DOUBLE PRECISION NOT NULL,
    model_tft_weight DOUBLE PRECISION,
    model_fingpt_weight DOUBLE PRECISION,
    details_json TEXT
)
"""
CREATE_FUSION_WEIGHT_CALIBRATION_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_fusion_weight_calibration_run_date "
    "ON fusion_weight_calibration (run_date)"
)

ALTER_ADD_TFT_FINGPT = [
    "ALTER TABLE fusion_weight_calibration ADD COLUMN IF NOT EXISTS model_tft_weight DOUBLE PRECISION",
    "ALTER TABLE fusion_weight_calibration ADD COLUMN IF NOT EXISTS model_fingpt_weight DOUBLE PRECISION",
]


def ensure_fusion_weight_calibration_table() -> None:
    """Create fusion_weight_calibration if missing; migrate older installs."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(CREATE_FUSION_WEIGHT_CALIBRATION_SQL)
            for sql in ALTER_ADD_TFT_FINGPT:
                cur.execute(sql)
            cur.execute(CREATE_FUSION_WEIGHT_CALIBRATION_INDEX_SQL)
        conn.commit()
    finally:
        conn.close()


def insert_fusion_weight_calibration(
    tickers: List[str],
    eval_start_date: str,
    eval_end_date: str,
    trading_days: int,
    forecast_days: int,
    grid_step: float,
    n_samples: int,
    accuracy: Optional[float],
    mean_brier: Optional[float],
    weights: Dict[str, float],
    details: Optional[Dict[str, Any]] = None,
) -> int:
    ensure_fusion_weight_calibration_table()
    row = (
        datetime.utcnow(),
        json.dumps([t.upper() for t in tickers]),
        eval_start_date,
        eval_end_date,
        trading_days,
        forecast_days,
        grid_step,
        n_samples,
        accuracy,
        mean_brier,
        float(weights["model_stock"]),
        float(weights["model_macro"]),
        float(weights["model_options_futures"]),
        float(weights["model_social"]),
        float(weights.get("model_tft", 0.0)),
        float(weights.get("model_fingpt", 0.0)),
        json.dumps(details) if details else None,
    )
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO fusion_weight_calibration (
                    run_date, tickers_json, eval_start_date, eval_end_date,
                    trading_days, forecast_days, grid_step, n_samples,
                    accuracy, mean_brier,
                    model_stock_weight, model_macro_weight,
                    model_options_futures_weight, model_social_weight,
                    model_tft_weight, model_fingpt_weight,
                    details_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                row,
            )
            rid = cur.fetchone()["id"]
        conn.commit()
        return int(rid)
    finally:
        conn.close()


def fetch_latest_optimal_weights() -> Optional[Dict[str, float]]:
    """Return latest calibrated weights for fusion, or None if table empty / error."""
    from config import DEFAULT_WEIGHTS

    try:
        ensure_fusion_weight_calibration_table()
    except Exception:
        return None
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT model_stock_weight, model_macro_weight,
                       model_options_futures_weight, model_social_weight,
                       model_tft_weight, model_fingpt_weight
                FROM fusion_weight_calibration
                ORDER BY run_date DESC
                LIMIT 1
                """
            )
            r = cur.fetchone()
        if not r:
            return None
        tft = r.get("model_tft_weight")
        fg = r.get("model_fingpt_weight")
        return {
            "model_stock": float(r["model_stock_weight"]),
            "model_macro": float(r["model_macro_weight"]),
            "model_options_futures": float(r["model_options_futures_weight"]),
            "model_social": float(r["model_social_weight"]),
            "model_tft": float(tft) if tft is not None else float(DEFAULT_WEIGHTS["model_tft"]),
            "model_fingpt": float(fg) if fg is not None else float(DEFAULT_WEIGHTS["model_fingpt"]),
        }
    except Exception:
        return None
    finally:
        conn.close()
