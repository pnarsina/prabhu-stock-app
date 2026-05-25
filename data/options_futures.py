"""
Options: nearest expiries from yfinance (volume, OI, ATM IV, simple skew).
Futures: try Yahoo ``{TICKER}=F`` (rare for equities); always attach ES=F as
broad **equity index future** context (not a claim about the stock's deliverable).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from data.returns import pct_return_1d
from data.short_interest import short_interest_payload_for_ticker

try:
    import yfinance as yf
except ImportError:
    yf = None


def _safe_float(x: Any) -> Optional[float]:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    try:
        v = float(x)
        if pd.isna(v):
            return None
        return v
    except (TypeError, ValueError):
        return None


def _underlying_history(sym: Any, period: str = "10d") -> Optional[pd.DataFrame]:
    try:
        h = sym.history(period=period, interval="1d", auto_adjust=True)
        if h is not None and not h.empty and "Close" in h.columns:
            return h
    except Exception:
        pass
    return None


def _underlying_spot_and_returns(sym: Any) -> tuple[Optional[float], Optional[float]]:
    """(last_close, return_1d_pct vs prior day)."""
    h = _underlying_history(sym, period="10d")
    if h is None or h.empty:
        return None, None
    close = h["Close"].astype(float)
    last = _safe_float(close.iloc[-1])
    r1 = pct_return_1d(close)
    return (last if last and last > 0 else None), r1


def _chain_slice_metrics(calls: pd.DataFrame, puts: pd.DataFrame, spot: float) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "call_volume": 0.0,
        "put_volume": 0.0,
        "call_oi": 0.0,
        "put_oi": 0.0,
        "atm_iv": None,
        "iv_skew_put_minus_call": None,
    }
    if calls is None or puts is None or calls.empty or puts.empty:
        return out

    if "volume" in calls.columns:
        out["call_volume"] = float(calls["volume"].fillna(0).sum())
    if "volume" in puts.columns:
        out["put_volume"] = float(puts["volume"].fillna(0).sum())
    if "openInterest" in calls.columns:
        out["call_oi"] = float(calls["openInterest"].fillna(0).sum())
    if "openInterest" in puts.columns:
        out["put_oi"] = float(puts["openInterest"].fillna(0).sum())

    if "strike" in calls.columns and "impliedVolatility" in calls.columns:
        strikes = calls["strike"].astype(float)
        idx = (strikes - spot).abs().idxmin()
        out["atm_iv"] = _safe_float(calls.loc[idx, "impliedVolatility"])

    if (
        "strike" in puts.columns
        and "impliedVolatility" in puts.columns
        and "strike" in calls.columns
        and "impliedVolatility" in calls.columns
    ):
        puts_otm = puts[puts["strike"].astype(float) <= spot * 0.98]
        calls_otm = calls[calls["strike"].astype(float) >= spot * 1.02]
        pv = puts_otm["impliedVolatility"].replace(0, pd.NA).dropna()
        cv = calls_otm["impliedVolatility"].replace(0, pd.NA).dropna()
        if len(pv) > 0 and len(cv) > 0:
            out["iv_skew_put_minus_call"] = float(pv.mean() - cv.mean())

    return out


def _merge_chain_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    m = {
        "call_volume": sum(r.get("call_volume") or 0 for r in rows),
        "put_volume": sum(r.get("put_volume") or 0 for r in rows),
        "call_oi": sum(r.get("call_oi") or 0 for r in rows),
        "put_oi": sum(r.get("put_oi") or 0 for r in rows),
        "atm_iv": rows[0].get("atm_iv"),
        "iv_skew_put_minus_call": rows[0].get("iv_skew_put_minus_call"),
    }
    return m


def _listed_future_row(ticker: str) -> Optional[Dict[str, Any]]:
    """Yahoo-style continuous future if it exists for this root symbol."""
    if yf is None:
        return None
    roots = [ticker, ticker.replace(".", "")]
    seen = set()
    for root in roots:
        sym = f"{root}=F"
        if sym in seen:
            continue
        seen.add(sym)
        try:
            fut = yf.Ticker(sym)
            h = fut.history(period="10d", interval="1d", auto_adjust=True)
            if h is None or h.empty or len(h) < 2 or "Close" not in h.columns:
                continue
            close = h["Close"].astype(float)
            last = _safe_float(close.iloc[-1])
            prev = _safe_float(close.iloc[-6]) if len(close) >= 6 else _safe_float(close.iloc[0])
            ret5 = None
            if last and prev and prev > 0:
                ret5 = (last / prev - 1.0) * 100.0
            ret1 = pct_return_1d(close)
            return {
                "symbol": sym,
                "last_close": last,
                "return_1d_pct": ret1,
                "return_5d_pct": ret5,
            }
        except Exception:
            continue
    return None


def _es_mini_proxy() -> Optional[Dict[str, Any]]:
    if yf is None:
        return None
    try:
        t = yf.Ticker("ES=F")
        h = t.history(period="1mo", interval="1d", auto_adjust=True)
        if h is None or h.empty or len(h) < 6 or "Close" not in h.columns:
            return None
        close = h["Close"].astype(float)
        last = _safe_float(close.iloc[-1])
        prev = _safe_float(close.iloc[-6])
        ret5 = None
        if last and prev and prev > 0:
            ret5 = (last / prev - 1.0) * 100.0
        ret1 = pct_return_1d(close)
        return {
            "symbol": "ES=F",
            "last_close": last,
            "return_1d_pct": ret1,
            "return_5d_pct": ret5,
        }
    except Exception:
        return None


def get_options_futures(ticker: str) -> Dict[str, Any]:
    """
    Pull equity options (up to two nearest listed expiries) and futures context.

    Backward-compatible keys: ``implied_volatility``, ``put_call_ratio``, ``open_interest``,
    ``futures_related`` (short text).
    """
    notes: List[str] = []
    base: Dict[str, Any] = {
        "options_available": False,
        "nearest_expiration": None,
        "second_expiration": None,
        "underlying_price": None,
        "underlying_return_1d_pct": None,
        "put_call_volume_ratio": None,
        "put_call_oi_ratio": None,
        "atm_implied_volatility": None,
        "iv_skew_put_minus_call": None,
        "total_option_volume": None,
        "total_open_interest": None,
        "listed_future": None,
        "equity_index_future_proxy": None,
        "implied_volatility": None,
        "put_call_ratio": None,
        "open_interest": None,
        "futures_related": None,
        "short_interest": {},
        "source": "none",
        "notes": notes,
    }

    if yf is None:
        notes.append("yfinance not installed.")
        base["short_interest"] = short_interest_payload_for_ticker(ticker)
        return base

    sym = yf.Ticker(ticker)
    spot, und_ret1 = _underlying_spot_and_returns(sym)
    base["underlying_price"] = spot
    base["underlying_return_1d_pct"] = und_ret1

    chain_rows: List[Dict[str, Any]] = []
    expirations: List[str] = []
    try:
        expirations = list(sym.options) if sym.options is not None else []
    except Exception as e:
        notes.append(f"Could not read option expirations: {e}")

    if spot and expirations:
        for exp in expirations[:2]:
            try:
                oc = sym.option_chain(exp)
                m = _chain_slice_metrics(oc.calls, oc.puts, spot)
                m["_exp"] = exp
                chain_rows.append(m)
            except Exception as e:
                notes.append(f"Option chain {exp}: {e}")
                break

    if chain_rows:
        merged = _merge_chain_metrics(chain_rows)
        base["options_available"] = True
        base["nearest_expiration"] = expirations[0] if expirations else None
        base["second_expiration"] = expirations[1] if len(expirations) > 1 else None
        cv, pv = merged.get("call_volume") or 0, merged.get("put_volume") or 0
        coi, poi = merged.get("call_oi") or 0, merged.get("put_oi") or 0
        base["total_option_volume"] = float(cv + pv)
        base["total_open_interest"] = float(coi + poi)
        base["atm_implied_volatility"] = merged.get("atm_iv")
        base["iv_skew_put_minus_call"] = merged.get("iv_skew_put_minus_call")
        if cv > 0:
            base["put_call_volume_ratio"] = float(pv / cv)
        if coi > 0:
            base["put_call_oi_ratio"] = float(poi / coi)
        base["implied_volatility"] = base["atm_implied_volatility"]
        base["put_call_ratio"] = base["put_call_volume_ratio"]
        base["open_interest"] = base["total_open_interest"]
        base["source"] = "yfinance"
    else:
        if not expirations:
            notes.append("No option expirations returned for this symbol (common for some tickers).")
        elif not spot:
            notes.append("Could not resolve underlying spot for options metrics.")

    # Per-symbol ``=F`` probes often 404 on common equities; only try when no options chain.
    listed = None if base["options_available"] else _listed_future_row(ticker)
    base["listed_future"] = listed
    base["equity_index_future_proxy"] = _es_mini_proxy()

    fr_parts = []
    if listed:
        fr_parts.append(f"Listed future {listed.get('symbol')}")
    if base.get("equity_index_future_proxy"):
        fr_parts.append("ES=F equity-index context")
    base["futures_related"] = "; ".join(fr_parts) if fr_parts else None
    base["source"] = "yfinance"

    base["short_interest"] = short_interest_payload_for_ticker(ticker)

    return base
