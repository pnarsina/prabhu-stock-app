"""
Broader market indicators: FRED (rates, inflation, employment, curve) + yfinance (^VIX, SPY).
FRED_API_KEY in .env unlocks full series; without it, VIX / SPY regime signals still load.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

import pandas as pd

from config import FRED_API_KEY

try:
    import yfinance as yf
except ImportError:
    yf = None


def _fred_fetch_observations(
    series_id: str,
    api_key: str,
    limit: int = 1,
) -> List[Dict[str, Any]]:
    if not api_key:
        return []
    params = urllib.parse.urlencode(
        {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": str(limit),
        }
    )
    url = f"https://api.stlouisfed.org/fred/series/observations?{params}"
    try:
        with urllib.request.urlopen(url, timeout=25) as resp:
            payload = json.loads(resp.read().decode())
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, TimeoutError):
        return []
    obs = payload.get("observations") or []
    return obs if isinstance(obs, list) else []


def _fred_latest_value(series_id: str, api_key: str) -> Optional[float]:
    for row in _fred_fetch_observations(series_id, api_key, limit=8):
        v = row.get("value")
        if v is None or v == ".":
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return None


def _fred_latest_date(series_id: str, api_key: str) -> Optional[str]:
    for row in _fred_fetch_observations(series_id, api_key, limit=8):
        d = row.get("date")
        v = row.get("value")
        if d and v not in (None, "."):
            return str(d)
    return None


def _fred_cpi_yoy_pct(api_key: str) -> Optional[float]:
    """Year-over-year % change in CPIAUCSL (not seasonally adjusted headline index level)."""
    obs = _fred_fetch_observations("CPIAUCSL", api_key, limit=24)
    levels: List[float] = []
    dates: List[str] = []
    for row in obs:
        v = row.get("value")
        d = row.get("date")
        if v in (None, ".") or not d:
            continue
        try:
            levels.append(float(v))
            dates.append(str(d))
        except (TypeError, ValueError):
            continue
    if len(levels) < 13:
        return None
    latest = levels[0]
    yago = levels[12]
    if yago <= 0 or latest <= 0:
        return None
    return (latest / yago - 1.0) * 100.0


def _yf_last_close(symbol: str, period: str = "3mo") -> Optional[float]:
    if yf is None:
        return None
    try:
        t = yf.Ticker(symbol)
        hist = t.history(period=period, interval="1d", auto_adjust=True)
        if hist is None or hist.empty or "Close" not in hist.columns:
            return None
        return float(hist["Close"].iloc[-1])
    except Exception:
        return None


def _yf_spy_20d_return() -> Optional[float]:
    if yf is None:
        return None
    try:
        t = yf.Ticker("SPY")
        hist = t.history(period="3mo", interval="1d", auto_adjust=True)
        if hist is None or hist.empty or len(hist["Close"]) < 22:
            return None
        close = hist["Close"].astype(float)
        last = float(close.iloc[-1])
        prev = float(close.iloc[-21])
        if prev <= 0:
            return None
        return (last / prev - 1.0) * 100.0
    except Exception:
        return None


def _as_timestamp(as_of: Any) -> pd.Timestamp:
    ts = pd.Timestamp(as_of)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _vix_spy_asof(as_of_date: Any) -> tuple[Optional[float], Optional[float]]:
    """VIX level and SPY 20-trading-day return % using Yahoo daily bars on or before as_of_date."""
    if yf is None:
        return None, None
    ts = _as_timestamp(as_of_date)
    start = ts - pd.Timedelta(days=400)
    vix: Optional[float] = None
    try:
        vh = yf.Ticker("^VIX").history(
            start=start, end=ts + pd.Timedelta(days=1), interval="1d", auto_adjust=True
        )
        if vh is not None and not vh.empty and "Close" in vh.columns:
            vh = vh[vh.index <= ts]
            if not vh.empty:
                vix = float(vh["Close"].iloc[-1])
    except Exception:
        pass
    spy_ret: Optional[float] = None
    try:
        sh = yf.Ticker("SPY").history(
            start=start, end=ts + pd.Timedelta(days=1), interval="1d", auto_adjust=True
        )
        if sh is None or sh.empty or "Close" not in sh.columns:
            return vix, None
        sh = sh[sh.index <= ts]
        if len(sh) < 22:
            return vix, None
        close = sh["Close"].astype(float)
        last = float(close.iloc[-1])
        prev = float(close.iloc[-21])
        if prev > 0:
            spy_ret = (last / prev - 1.0) * 100.0
    except Exception:
        pass
    return vix, spy_ret


def _get_macro_indicators_historical(as_of_date: Any) -> Dict[str, Any]:
    """
    Point-in-time style macro for backtests: VIX + SPY momentum from Yahoo bars <= as_of_date.
    FRED omitted (would need vintage series for true historical accuracy).
    """
    notes: List[str] = [
        "Historical as-of: FRED omitted; VIX and SPY 20d return use Yahoo daily bars on or before date."
    ]
    vix, spy_20d = _vix_spy_asof(as_of_date)
    if yf is None:
        notes.append("yfinance missing.")
    elif vix is None and spy_20d is None:
        notes.append("Could not load ^VIX or SPY for as-of date.")
    return {
        "interest_rate": None,
        "inflation_proxy": None,
        "employment_rate": None,
        "market_rotation": spy_20d,
        "vix": vix,
        "fed_funds_rate": None,
        "treasury_10y": None,
        "yield_curve_10y2y": None,
        "unemployment_rate": None,
        "cpi_yoy_pct": None,
        "spy_20d_return_pct": spy_20d,
        "as_of_fred": None,
        "as_of_date": str(_as_timestamp(as_of_date).date()),
        "source": "yfinance_historical_slice",
        "notes": notes,
    }


def get_macro_indicators(as_of_date: Optional[Any] = None) -> Dict[str, Any]:
    """
    Return macro / broad-market indicators for Model 2 and UI.

    ``as_of_date``: if set, return VIX/SPY metrics using data on or before that calendar date
    (for backtests). If ``None``, use live FRED + Yahoo (current behavior).

    Keys are stable for ``predict_macro`` and the Streamlit macro table.
    """
    if as_of_date is not None:
        return _get_macro_indicators_historical(as_of_date)
    return _get_macro_indicators_live()


def _get_macro_indicators_live() -> Dict[str, Any]:
    """Live macro: FRED + Yahoo (latest)."""
    notes: List[str] = []
    api_key = FRED_API_KEY

    fed_funds = _fred_latest_value("DFF", api_key) if api_key else None
    treasury_10y = _fred_latest_value("DGS10", api_key) if api_key else None
    yield_curve = _fred_latest_value("T10Y2Y", api_key) if api_key else None
    unrate = _fred_latest_value("UNRATE", api_key) if api_key else None
    cpi_yoy = _fred_cpi_yoy_pct(api_key) if api_key else None

    if not api_key:
        notes.append("FRED_API_KEY not set; FRED series omitted. Set it in next-gen/.env for rates/CPI/jobs.")

    vix = _yf_last_close("^VIX", period="1mo")
    spy_20d = _yf_spy_20d_return()

    if yf is None:
        notes.append("yfinance missing; install yfinance for VIX and SPY regime.")
    elif vix is None and spy_20d is None:
        notes.append("Could not load ^VIX or SPY from Yahoo.")

    dates_fred: List[str] = []
    if api_key:
        for sid in ("DFF", "DGS10", "T10Y2Y", "UNRATE"):
            d = _fred_latest_date(sid, api_key)
            if d:
                dates_fred.append(d)
    if api_key and fed_funds is None and treasury_10y is None:
        notes.append("FRED returned no usable observations; check API key and network.")

    source_parts = []
    if api_key and (fed_funds is not None or treasury_10y is not None or unrate is not None):
        source_parts.append("fred")
    if vix is not None or spy_20d is not None:
        source_parts.append("yfinance")
    source = "+".join(source_parts) if source_parts else "none"

    # Backward-compatible names used elsewhere
    out: Dict[str, Any] = {
        "interest_rate": fed_funds,
        "inflation_proxy": cpi_yoy,
        "employment_rate": None,
        "market_rotation": spy_20d,
        "vix": vix,
        "fed_funds_rate": fed_funds,
        "treasury_10y": treasury_10y,
        "yield_curve_10y2y": yield_curve,
        "unemployment_rate": unrate,
        "cpi_yoy_pct": cpi_yoy,
        "spy_20d_return_pct": spy_20d,
        "as_of_fred": max(dates_fred) if dates_fred else None,
        "source": source,
        "notes": notes,
    }
    return out
