"""
Database schema and operations for stockspred.
PostgreSQL database stores prediction runs with probabilities and metrics; actual outcomes
can be filled later for comparison.
"""
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

import psycopg2
from psycopg2.extras import RealDictCursor

from config import PG_PASSWORD, SHORT_INTEREST_ENABLED, get_pg_dsn

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS prediction_runs (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMP NOT NULL,
    ticker TEXT NOT NULL,
    as_of_date DATE NOT NULL,
    forecast_days INTEGER NOT NULL,
    close_at_prediction DOUBLE PRECISION,
    fused_p_up DOUBLE PRECISION NOT NULL,
    fused_p_down DOUBLE PRECISION NOT NULL,
    model_stock_p_up DOUBLE PRECISION,
    model_stock_p_down DOUBLE PRECISION,
    model_macro_p_up DOUBLE PRECISION,
    model_macro_p_down DOUBLE PRECISION,
    model_options_futures_p_up DOUBLE PRECISION,
    model_options_futures_p_down DOUBLE PRECISION,
    model_social_p_up DOUBLE PRECISION,
    model_social_p_down DOUBLE PRECISION,
    model_tft_p_up DOUBLE PRECISION,
    model_tft_p_down DOUBLE PRECISION,
    model_fingpt_p_up DOUBLE PRECISION,
    model_fingpt_p_down DOUBLE PRECISION,
    weights_json TEXT,
    pe_ratio DOUBLE PRECISION,
    peg_ratio DOUBLE PRECISION,
    pb_ratio DOUBLE PRECISION,
    ps_ratio DOUBLE PRECISION,
    eps DOUBLE PRECISION,
    operating_margin DOUBLE PRECISION,
    debt_to_equity DOUBLE PRECISION,
    free_cash_flow DOUBLE PRECISION,
    market_cap DOUBLE PRECISION,
    rsi DOUBLE PRECISION,
    atr DOUBLE PRECISION,
    macd_histogram DOUBLE PRECISION,
    bollinger_squeeze DOUBLE PRECISION,
    volume_surge DOUBLE PRECISION,
    actual_close_date DATE,
    actual_close_price DOUBLE PRECISION,
    actual_return_pct DOUBLE PRECISION,
    outcome_up INTEGER,
    daily_forecast_json TEXT
)
"""
CREATE_INDEXES_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_prediction_runs_ticker ON prediction_runs(ticker)",
    "CREATE INDEX IF NOT EXISTS idx_prediction_runs_as_of ON prediction_runs(as_of_date)",
    "CREATE INDEX IF NOT EXISTS idx_prediction_runs_actual ON prediction_runs(actual_close_date)",
]


def get_connection():
    if not PG_PASSWORD:
        raise RuntimeError(
            "PostgreSQL password is missing. Set PGPASSWORD in next-gen/.env "
            "(same folder as app.py). If PGPASSWORD is set empty in your system environment, "
            "remove it or rely on the updated app which loads .env with override."
        )
    return psycopg2.connect(get_pg_dsn(), cursor_factory=RealDictCursor)


def init_db() -> None:
    """Create prediction_runs and stock_history tables if they do not exist. Database must already exist."""
    from db.historical import _ensure_table as ensure_stock_history
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(CREATE_TABLE_SQL)
            for sql in CREATE_INDEXES_SQL:
                cur.execute(sql)
            cur.execute(
                "ALTER TABLE prediction_runs ADD COLUMN IF NOT EXISTS daily_forecast_json TEXT"
            )
            for alt in (
                "ALTER TABLE prediction_runs ADD COLUMN IF NOT EXISTS model_tft_p_up DOUBLE PRECISION",
                "ALTER TABLE prediction_runs ADD COLUMN IF NOT EXISTS model_tft_p_down DOUBLE PRECISION",
                "ALTER TABLE prediction_runs ADD COLUMN IF NOT EXISTS model_fingpt_p_up DOUBLE PRECISION",
                "ALTER TABLE prediction_runs ADD COLUMN IF NOT EXISTS model_fingpt_p_down DOUBLE PRECISION",
            ):
                cur.execute(alt)
        conn.commit()
        ensure_stock_history()
        try:
            from db.fusion_calibration import ensure_fusion_weight_calibration_table

            ensure_fusion_weight_calibration_table()
        except Exception:
            pass
        if SHORT_INTEREST_ENABLED:
            try:
                from db.short_interest import ensure_short_interest_table

                ensure_short_interest_table()
            except Exception:
                pass
    finally:
        conn.close()


def _scalar(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _row_to_dict(row) -> Dict[str, Any]:
    """RealDictCursor returns dict-like; convert to plain dict and stringify dates for JSON/display."""
    if row is None:
        return {}
    d = dict(row)
    for k, v in list(d.items()):
        if hasattr(v, "isoformat"):  # date, datetime
            d[k] = v.isoformat() if v else None
    return d


def insert_prediction(
    ticker: str,
    as_of_date: str,
    close_at_prediction: float,
    fused: Dict[str, Any],
    weights: Dict[str, float],
    fundamentals: Dict[str, Any],
    indicators: Dict[str, Any],
    forecast_days: int = 10,
) -> int:
    """
    Insert one prediction run. Returns the new row id.
    """
    init_db()
    per = fused.get("per_model") or {}
    daily_forecast = fused.get("daily_forecast") or []
    created_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    def _per_p_up(key: str) -> Optional[float]:
        m = per.get(key) or {}
        pr = m.get("p_reaching")
        pp = m.get("predicted_price")
        if pr is not None and close_at_prediction and pp is not None:
            return pr if pp >= close_at_prediction else 1 - pr
        return None

    def last_indicator(name: str) -> Optional[float]:
        s = indicators.get(name)
        if s is None:
            return None
        try:
            import pandas as pd
            if isinstance(s, pd.Series) and s.last_valid_index() is not None:
                return float(s.dropna().iloc[-1])
        except Exception:
            pass
        return None

    daily_forecast_json = json.dumps(daily_forecast) if daily_forecast else None
    row = (
        created_at,
        ticker.upper(),
        as_of_date,
        forecast_days,
        _scalar(close_at_prediction),
        _scalar(fused.get("p_up")),
        _scalar(fused.get("p_down")),
        _scalar(_per_p_up("model_stock")),
        _scalar(None if _per_p_up("model_stock") is None else 1 - _per_p_up("model_stock")),
        _scalar(_per_p_up("model_macro")),
        _scalar(None if _per_p_up("model_macro") is None else 1 - _per_p_up("model_macro")),
        _scalar(_per_p_up("model_options_futures")),
        _scalar(None if _per_p_up("model_options_futures") is None else 1 - _per_p_up("model_options_futures")),
        _scalar(_per_p_up("model_social")),
        _scalar(None if _per_p_up("model_social") is None else 1 - _per_p_up("model_social")),
        _scalar(_per_p_up("model_tft")),
        _scalar(None if _per_p_up("model_tft") is None else 1 - _per_p_up("model_tft")),
        _scalar(_per_p_up("model_fingpt")),
        _scalar(None if _per_p_up("model_fingpt") is None else 1 - _per_p_up("model_fingpt")),
        json.dumps(weights) if weights else None,
        _scalar(fundamentals.get("pe_ratio")),
        _scalar(fundamentals.get("peg_ratio")),
        _scalar(fundamentals.get("pb_ratio")),
        _scalar(fundamentals.get("ps_ratio")),
        _scalar(fundamentals.get("eps")),
        _scalar(fundamentals.get("operating_margin")),
        _scalar(fundamentals.get("debt_to_equity")),
        _scalar(fundamentals.get("free_cash_flow")),
        _scalar(fundamentals.get("market_cap")),
        last_indicator("rsi"),
        last_indicator("atr"),
        last_indicator("macd_histogram"),
        last_indicator("bollinger_squeeze"),
        last_indicator("volume_surge"),
        daily_forecast_json,
    )
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO prediction_runs (
                    created_at, ticker, as_of_date, forecast_days, close_at_prediction,
                    fused_p_up, fused_p_down,
                    model_stock_p_up, model_stock_p_down, model_macro_p_up, model_macro_p_down,
                    model_options_futures_p_up, model_options_futures_p_down, model_social_p_up, model_social_p_down,
                    model_tft_p_up, model_tft_p_down, model_fingpt_p_up, model_fingpt_p_down,
                    weights_json,
                    pe_ratio, peg_ratio, pb_ratio, ps_ratio, eps, operating_margin, debt_to_equity, free_cash_flow, market_cap,
                    rsi, atr, macd_histogram, bollinger_squeeze, volume_surge, daily_forecast_json
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                RETURNING id
                """,
                row,
            )
            out = cur.fetchone()
            run_id = out["id"] if out else None
        conn.commit()
        return run_id
    finally:
        conn.close()


def update_actuals(
    run_id: int,
    actual_close_date: str,
    actual_close_price: float,
    close_at_prediction: float,
) -> None:
    """Set actual outcome for a prediction run."""
    if not close_at_prediction or close_at_prediction <= 0:
        return
    actual_return_pct = (actual_close_price - close_at_prediction) / close_at_prediction * 100
    outcome_up = 1 if actual_return_pct > 0 else 0
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE prediction_runs
                SET actual_close_date = %s, actual_close_price = %s, actual_return_pct = %s, outcome_up = %s
                WHERE id = %s
                """,
                (actual_close_date, actual_close_price, actual_return_pct, outcome_up, run_id),
            )
        conn.commit()
    finally:
        conn.close()


def get_all_predictions(
    ticker: Optional[str] = None,
    limit: int = 500,
) -> List[Dict[str, Any]]:
    """Return all prediction runs (optionally for one ticker) as list of dicts."""
    init_db()
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            if ticker:
                cur.execute(
                    "SELECT * FROM prediction_runs WHERE ticker = %s ORDER BY created_at DESC LIMIT %s",
                    (ticker.upper(), limit),
                )
            else:
                cur.execute(
                    "SELECT * FROM prediction_runs ORDER BY created_at DESC LIMIT %s",
                    (limit,),
                )
            rows = cur.fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


def get_predictions_with_actuals(
    ticker: Optional[str] = None,
    limit: int = 500,
) -> List[Dict[str, Any]]:
    """Return prediction runs that have actual_close_date set (for comparison view)."""
    init_db()
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            if ticker:
                cur.execute(
                    """SELECT * FROM prediction_runs
                       WHERE actual_close_date IS NOT NULL AND ticker = %s
                       ORDER BY as_of_date DESC LIMIT %s""",
                    (ticker.upper(), limit),
                )
            else:
                cur.execute(
                    """SELECT * FROM prediction_runs
                       WHERE actual_close_date IS NOT NULL
                       ORDER BY as_of_date DESC LIMIT %s""",
                    (limit,),
                )
            rows = cur.fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


def get_runs_missing_actuals(forecast_days: int = 10) -> List[Dict[str, Any]]:
    """Return prediction runs that don't have actuals yet (for backfill)."""
    init_db()
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, ticker, as_of_date, forecast_days, close_at_prediction
                   FROM prediction_runs WHERE actual_close_date IS NULL AND close_at_prediction IS NOT NULL
                   ORDER BY as_of_date DESC""",
            )
            rows = cur.fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()
