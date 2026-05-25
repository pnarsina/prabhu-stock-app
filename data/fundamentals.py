"""
Fundamental metrics: P/E, PEG, P/B, P/S, EPS, Operating Margin, Debt/Equity, Free Cash Flow.
"""
from typing import Any, Dict, Optional

try:
    import yfinance as yf
except ImportError:
    yf = None


def get_fundamentals(ticker: str) -> Dict[str, Any]:
    """
    Return dict of fundamental metrics. Keys in snake_case; None when unavailable.
    """
    if yf is None:
        return _empty_fundamentals()
    sym = yf.Ticker(ticker)
    info = sym.info
    if not info:
        return _empty_fundamentals()

    def _get(*keys, default=None):
        for k in keys:
            v = info.get(k)
            if v is not None:
                return v
        return default

    return {
        "pe_ratio": _get("trailingPE", "forwardPE"),
        "peg_ratio": _get("pegRatio"),
        "pb_ratio": _get("priceToBook"),
        "ps_ratio": _get("priceToSalesTrailing12Months"),
        "eps": _get("trailingEps", "forwardEps"),
        "operating_margin": _get("operatingMargins"),
        "debt_to_equity": _get("debtToEquity"),
        "free_cash_flow": _get("freeCashflow"),
        "market_cap": _get("marketCap"),
        "earnings_growth": _get("earningsGrowth"),
    }


def _empty_fundamentals() -> Dict[str, Any]:
    return {
        "pe_ratio": None,
        "peg_ratio": None,
        "pb_ratio": None,
        "ps_ratio": None,
        "eps": None,
        "operating_margin": None,
        "debt_to_equity": None,
        "free_cash_flow": None,
        "market_cap": None,
        "earnings_growth": None,
    }
