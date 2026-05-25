"""
Historical and minute-level stock price data.
- Historical (daily): Stored in PostgreSQL; only delta fetched from Yahoo API.
- Minute-level: Always fetched from Yahoo API (no caching).
"""
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional

try:
    import yfinance as yf
except ImportError:
    yf = None

from db.historical import (
    get_stored_max_date,
    get_historical_from_db,
    insert_historical_batch,
    _period_to_start_end,
)


def get_historical(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Fetch daily historical OHLCV. Uses PostgreSQL as cache:
    - If we have stored data: fetch only delta (new days) from Yahoo, insert, return full from DB.
    - If no stored data: fetch full period from Yahoo, insert, return.
    """
    if yf is None:
        raise ImportError("Install yfinance: pip install yfinance")
    if interval != "1d":
        # Non-daily not cached; fetch directly
        sym = yf.Ticker(ticker)
        df = sym.history(period=period, interval=interval)
        if df.empty:
            return pd.DataFrame()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df

    start_str, end_str = _period_to_start_end(period)
    max_stored = get_stored_max_date(ticker)

    if max_stored is None:
        # No cached data: fetch full from Yahoo
        sym = yf.Ticker(ticker)
        df = sym.history(period=period, interval="1d")
        if df.empty:
            return pd.DataFrame()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        insert_historical_batch(ticker, df)
        return df

    # Have cached data: fetch delta (from day after max_stored to today)
    max_dt = pd.Timestamp(max_stored)
    delta_start = (max_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if delta_start > end_str:
        # Already up to date; return from DB
        return get_historical_from_db(ticker, start_str, end_str)

    sym = yf.Ticker(ticker)
    delta_df = sym.history(start=delta_start, end=end_str, interval="1d")
    if not delta_df.empty:
        delta_df.index = pd.to_datetime(delta_df.index).tz_localize(None)
        insert_historical_batch(ticker, delta_df)

    return get_historical_from_db(ticker, start_str, end_str)


def get_minute_data(
    ticker: str,
    last_n_days: int = 1,
) -> pd.DataFrame:
    """Fetch minute-level data for the last trading day(s). Always queries Yahoo API (no caching)."""
    if yf is None:
        raise ImportError("Install yfinance: pip install yfinance")
    sym = yf.Ticker(ticker)
    df = sym.history(period="5d", interval="1m")
    if df.empty:
        return pd.DataFrame()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    if last_n_days == 1 and not df.empty:
        last_date = df.index.date[-1]
        df = df[df.index.date == last_date]
    return df
