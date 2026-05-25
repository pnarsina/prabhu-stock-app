"""
Day-over-day price change helpers (percent change: price/prev - 1).
Used by stock/options/futures feature paths so models consume returns, not raw levels.
"""
from __future__ import annotations

from typing import Any, Optional

import pandas as pd


def pct_return_1d(close: pd.Series) -> Optional[float]:
    """
    Last bar's percent change vs previous trading day's close.
    Returns None if fewer than 2 points or invalid values.
    """
    if close is None or len(close) < 2:
        return None
    s = close.astype(float).dropna()
    if len(s) < 2:
        return None
    prev = float(s.iloc[-2])
    last = float(s.iloc[-1])
    if prev == 0 or pd.isna(prev) or pd.isna(last):
        return None
    return (last / prev - 1.0) * 100.0


def pct_return_n_back(close: pd.Series, n_bars_back: int) -> Optional[float]:
    """
    Percent change over n calendar rows: last vs close n rows ago (n>=1).
    For n=5 this matches prior 5-trading-day window when data is daily.
    """
    if close is None or len(close) < n_bars_back + 1:
        return None
    s = close.astype(float).dropna()
    if len(s) < n_bars_back + 1:
        return None
    prev = float(s.iloc[-(n_bars_back + 1)])
    last = float(s.iloc[-1])
    if prev == 0 or pd.isna(prev) or pd.isna(last):
        return None
    return (last / prev - 1.0) * 100.0


def safe_float(x: Any) -> Optional[float]:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    try:
        v = float(x)
        if pd.isna(v):
            return None
        return v
    except (TypeError, ValueError):
        return None
