"""
Backfill actual_close_date, actual_close_price, actual_return_pct, outcome_up
for prediction runs that don't have them yet. Uses yfinance to get future close.
"""
from typing import List, Optional

try:
    import yfinance as yf
except ImportError:
    yf = None

from .schema import get_runs_missing_actuals, update_actuals


def _trading_day_close_after(
    ticker: str,
    as_of_date: str,
    n_trading_days: int,
) -> Optional[tuple]:
    """
    Return (date_str, close_price) for the n_trading_days-th trading day after as_of_date.
    Returns None if not enough data (e.g. prediction too recent).
    """
    if yf is None:
        return None
    import pandas as pd
    sym = yf.Ticker(ticker)
    # Get enough history: from as_of_date to +60 calendar days to cover ~10 trading days
    df = sym.history(start=as_of_date, end=pd.Timestamp(as_of_date) + pd.Timedelta(days=60), interval="1d")
    if df is None or df.empty or "Close" not in df.columns:
        return None
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    # Rows after as_of_date (exclude as_of_date itself for "next" days)
    after = df[df.index > pd.Timestamp(as_of_date)]
    if len(after) < n_trading_days:
        return None
    row = after.iloc[n_trading_days - 1]
    date_str = pd.Timestamp(row.name).strftime("%Y-%m-%d")
    return (date_str, float(row["Close"]))


def backfill_actuals(forecast_days: int = 10) -> List[int]:
    """
    For each prediction run missing actuals, fetch actual close forecast_days trading days
    after as_of_date and update the row. Returns list of run ids that were updated.
    """
    updated = []
    for run in get_runs_missing_actuals(forecast_days):
        run_id = run["id"]
        ticker = run["ticker"]
        as_of_date = run["as_of_date"]
        close_at_pred = run["close_at_prediction"]
        n_days = run.get("forecast_days") or forecast_days
        result = _trading_day_close_after(ticker, as_of_date, n_days)
        if result is None:
            continue
        actual_date, actual_price = result
        update_actuals(run_id, actual_date, actual_price, close_at_pred)
        updated.append(run_id)
    return updated
