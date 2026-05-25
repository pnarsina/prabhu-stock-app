"""
PostgreSQL cache for short interest (manual CSV / future API ingest).
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from db.schema import get_connection

CREATE_SHORT_INTEREST_SQL = """
CREATE TABLE IF NOT EXISTS short_interest_daily (
    ticker TEXT NOT NULL,
    as_of_date DATE NOT NULL,
    short_interest_shares BIGINT,
    short_interest_pct_float DOUBLE PRECISION,
    days_to_cover DOUBLE PRECISION,
    source TEXT,
    raw_json TEXT,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (ticker, as_of_date)
)
"""

CREATE_SHORT_INTEREST_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_short_interest_ticker_date "
    "ON short_interest_daily (ticker, as_of_date DESC)"
)


def ensure_short_interest_table() -> None:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(CREATE_SHORT_INTEREST_SQL)
            cur.execute(CREATE_SHORT_INTEREST_INDEX_SQL)
        conn.commit()
    finally:
        conn.close()


def fetch_latest_short_interest(ticker: str) -> Optional[Dict[str, Any]]:
    """Latest row by as_of_date for ticker, or None."""
    try:
        ensure_short_interest_table()
    except Exception:
        return None
    sym = (ticker or "").strip().upper()
    if not sym:
        return None
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ticker, as_of_date, short_interest_shares, short_interest_pct_float,
                       days_to_cover, source, raw_json
                FROM short_interest_daily
                WHERE ticker = %s
                ORDER BY as_of_date DESC
                LIMIT 1
                """,
                (sym,),
            )
            r = cur.fetchone()
        if not r:
            return None
        out = dict(r)
        if hasattr(out.get("as_of_date"), "isoformat"):
            out["as_of_date"] = out["as_of_date"].isoformat()
        return out
    except Exception:
        return None
    finally:
        conn.close()


def upsert_short_interest_row(
    ticker: str,
    as_of_date: str,
    short_interest_shares: Optional[int] = None,
    short_interest_pct_float: Optional[float] = None,
    days_to_cover: Optional[float] = None,
    source: str = "csv",
    raw: Optional[Dict[str, Any]] = None,
) -> None:
    ensure_short_interest_table()
    sym = ticker.strip().upper()
    raw_json = json.dumps(raw) if raw else None
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO short_interest_daily (
                    ticker, as_of_date, short_interest_shares, short_interest_pct_float,
                    days_to_cover, source, raw_json, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (ticker, as_of_date) DO UPDATE SET
                    short_interest_shares = EXCLUDED.short_interest_shares,
                    short_interest_pct_float = EXCLUDED.short_interest_pct_float,
                    days_to_cover = EXCLUDED.days_to_cover,
                    source = EXCLUDED.source,
                    raw_json = EXCLUDED.raw_json,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    sym,
                    as_of_date,
                    short_interest_shares,
                    short_interest_pct_float,
                    days_to_cover,
                    source,
                    raw_json,
                    datetime.utcnow(),
                ),
            )
        conn.commit()
    finally:
        conn.close()


def load_short_interest_csv_rows(rows: List[Dict[str, Any]], source: str = "csv") -> int:
    """
    Upsert rows with keys: ticker, as_of_date (YYYY-MM-DD),
    optional short_interest_shares, short_interest_pct_float, days_to_cover.
    """
    n = 0
    for row in rows:
        t = (row.get("ticker") or row.get("symbol") or "").strip().upper()
        d = row.get("as_of_date") or row.get("date") or row.get("Date")
        if not t or not d:
            continue
        if hasattr(d, "isoformat"):
            d_str = d.isoformat()[:10]
        else:
            d_str = str(d)[:10]
        shares = row.get("short_interest_shares")
        if shares is None and row.get("short_interest") is not None:
            try:
                shares = int(float(row["short_interest"]))
            except (TypeError, ValueError):
                shares = None
        pct = row.get("short_interest_pct_float")
        if pct is None and row.get("short_pct_float") is not None:
            try:
                pct = float(row["short_pct_float"])
            except (TypeError, ValueError):
                pct = None
        dtc = row.get("days_to_cover")
        if dtc is not None:
            try:
                dtc = float(dtc)
            except (TypeError, ValueError):
                dtc = None
        upsert_short_interest_row(
            ticker=t,
            as_of_date=d_str,
            short_interest_shares=int(shares) if shares is not None else None,
            short_interest_pct_float=float(pct) if pct is not None else None,
            days_to_cover=dtc,
            source=source,
            raw=row,
        )
        n += 1
    return n
