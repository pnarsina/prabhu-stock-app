"""
Short interest: read from PostgreSQL (populated via CSV or future API).

Expected CSV columns (flexible names):
  ticker, as_of_date (or date), short_interest_shares (or short_interest),
  short_interest_pct_float (or short_pct_float), days_to_cover
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config import SHORT_INTEREST_ENABLED


def short_interest_payload_for_ticker(ticker: str) -> Dict[str, Any]:
    """
    Normalized block for options/futures bundle and models.
    """
    empty: Dict[str, Any] = {
        "short_interest_shares": None,
        "short_interest_pct_float": None,
        "days_to_cover": None,
        "as_of_date": None,
        "source": "none",
    }
    if not SHORT_INTEREST_ENABLED:
        out = dict(empty)
        out["source"] = "disabled"
        return out
    try:
        from db.short_interest import fetch_latest_short_interest

        row = fetch_latest_short_interest(ticker)
    except Exception:
        return dict(empty)

    if not row:
        return dict(empty)

    return {
        "short_interest_shares": row.get("short_interest_shares"),
        "short_interest_pct_float": row.get("short_interest_pct_float"),
        "days_to_cover": row.get("days_to_cover"),
        "as_of_date": row.get("as_of_date"),
        "source": row.get("source") or "db",
    }


def load_short_interest_csv(path: str | Path, source: str = "csv") -> int:
    """
    Load a CSV/Parquet file into short_interest_daily. Returns number of rows upserted.
    """
    from db.short_interest import load_short_interest_csv_rows

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    if p.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    if df.empty:
        return 0
    rows: List[Dict[str, Any]] = df.to_dict(orient="records")
    return load_short_interest_csv_rows(rows, source=source)


def short_interest_csv_path_from_env() -> Optional[str]:
    return (os.environ.get("SHORT_INTEREST_CSV") or "").strip() or None
