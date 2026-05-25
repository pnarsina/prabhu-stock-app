"""
PostgreSQL storage for historical daily OHLCV data. Used to cache historical
data and only fetch delta from Yahoo API on subsequent requests.
"""
from datetime import datetime, timedelta
from typing import Optional, Tuple

import pandas as pd

from .schema import get_connection, init_db

STOCK_HISTORY_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS stock_history (
    ticker TEXT NOT NULL,
    date DATE NOT NULL,
    open DOUBLE PRECISION,
    high DOUBLE PRECISION,
    low DOUBLE PRECISION,
    close DOUBLE PRECISION,
    adj_close DOUBLE PRECISION,
    volume BIGINT,
    PRIMARY KEY (ticker, date)
);
CREATE INDEX IF NOT EXISTS idx_stock_history_ticker_date ON stock_history(ticker, date);
"""


def _ensure_table():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(STOCK_HISTORY_TABLE_SQL)
        conn.commit()
    finally:
        conn.close()


def get_stored_max_date(ticker: str) -> Optional[str]:
    """Return the latest date (YYYY-MM-DD) stored for ticker, or None if no data."""
    _ensure_table()
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT MAX(date) as max_date FROM stock_history WHERE ticker = %s",
                (ticker.upper(),),
            )
            row = cur.fetchone()
        if row and row.get("max_date"):
            d = row["max_date"]
            return d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)
        return None
    finally:
        conn.close()


def get_historical_from_db(
    ticker: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Load historical data from DB for ticker between start_date and end_date (inclusive)."""
    _ensure_table()
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT date, open, high, low, close, adj_close, volume
                FROM stock_history
                WHERE ticker = %s AND date >= %s AND date <= %s
                ORDER BY date
                """,
                (ticker.upper(), start_date, end_date),
            )
            rows = cur.fetchall()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame([dict(r) for r in rows])
        df = df.rename(columns={"date": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "adj_close": "Adj Close", "volume": "Volume"})
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
        return df
    finally:
        conn.close()


def insert_historical_batch(ticker: str, df: pd.DataFrame) -> int:
    """Insert or upsert rows into stock_history. Returns count of rows inserted."""
    if df is None or df.empty:
        return 0
    _ensure_table()
    ticker = ticker.upper()
    conn = get_connection()
    try:
        def _f(val, default=None):
            if val is None or (hasattr(val, "__float__") and pd.isna(val)):
                return default
            try:
                return float(val)
            except (TypeError, ValueError):
                return default

        def _v(val, default=None):
            if val is None or (hasattr(val, "__float__") and pd.isna(val)):
                return default
            try:
                return int(val)
            except (TypeError, ValueError):
                return default

        with conn.cursor() as cur:
            for idx, row in df.iterrows():
                dt = idx if hasattr(idx, "strftime") else pd.Timestamp(idx)
                date_str = dt.strftime("%Y-%m-%d") if hasattr(dt, "strftime") else str(dt)[:10]
                o = _f(row.get("Open", row.get("open")))
                h = _f(row.get("High", row.get("high")))
                l = _f(row.get("Low", row.get("low")))
                c = _f(row.get("Close", row.get("close")))
                adj = _f(row.get("Adj Close", row.get("adj_close")), c)
                vol = _v(row.get("Volume", row.get("volume")))
                cur.execute(
                    """
                    INSERT INTO stock_history (ticker, date, open, high, low, close, adj_close, volume)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (ticker, date) DO UPDATE SET
                        open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
                        close = EXCLUDED.close, adj_close = EXCLUDED.adj_close, volume = EXCLUDED.volume
                    """,
                    (ticker, date_str, o, h, l, c, adj or c, vol),
                )
        conn.commit()
        return len(df)
    finally:
        conn.close()


def _period_to_start_end(period: str) -> Tuple[str, str]:
    """Convert yfinance period (e.g. '1y', '2y', '5y') to (start_date, end_date)."""
    today = datetime.utcnow().date()
    end_str = today.strftime("%Y-%m-%d")
    m = {"1d": 1, "5d": 5, "1mo": 31, "3mo": 93, "6mo": 183, "1y": 365, "2y": 730, "5y": 1825, "10y": 3650}
    days = m.get(period, 730)
    start = today - timedelta(days=days)
    start_str = start.strftime("%Y-%m-%d")
    return start_str, end_str
