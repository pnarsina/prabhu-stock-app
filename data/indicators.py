"""
Technical / breakout indicators: Bollinger Bands, ATR, Volume surge, OBV, VWAP, RSI, MACD, Daily closing range.
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional


def _ensure_series(s: pd.Series) -> pd.Series:
    if s is None or (isinstance(s, pd.Series) and s.empty):
        return pd.Series(dtype=float)
    return s.astype(float)


def bollinger_bands(close: pd.Series, window: int = 20, num_std: float = 2.0) -> Dict[str, pd.Series]:
    """Middle = SMA(close), Upper/Lower = middle ± num_std * std(close). Squeeze = (upper - lower) / middle."""
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    squeeze = (upper - lower) / mid.replace(0, np.nan)
    return {"upper": upper, "middle": mid, "lower": lower, "squeeze": squeeze}


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average True Range."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume."""
    direction = np.sign(close.diff())
    direction.iloc[0] = 0
    return (volume * direction).cumsum()


def vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    """Volume-Weighted Average Price: typical price * volume cumsum / volume cumsum."""
    typical = (high + low + close) / 3
    return (typical * volume).cumsum() / volume.cumsum().replace(0, np.nan)


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> Dict[str, pd.Series]:
    """MACD line, signal line, histogram."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return {"macd": macd_line, "signal": signal_line, "histogram": hist}


def daily_closing_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """(Close - Low) / (High - Low); 0 if range is 0."""
    r = high - low
    return (close - low) / r.replace(0, np.nan)


def volume_surge(volume: pd.Series, window: int = 20) -> pd.Series:
    """Volume / rolling mean(volume)."""
    return volume / volume.rolling(window).mean().replace(0, np.nan)


def compute_indicators(
    df: pd.DataFrame,
    high_col: str = "High",
    low_col: str = "Low",
    close_col: str = "Close",
    volume_col: str = "Volume",
) -> Dict[str, pd.Series]:
    """
    Compute all breakout/technical indicators from OHLCV DataFrame.
    Returns dict of series; keys: bollinger_*, atr, obv, vwap, rsi, macd_*, daily_closing_range, volume_surge.
    """
    if df.empty or close_col not in df.columns:
        return {}
    high = _ensure_series(df[high_col]) if high_col in df.columns else df[close_col]
    low = _ensure_series(df[low_col]) if low_col in df.columns else df[close_col]
    close = _ensure_series(df[close_col])
    volume = _ensure_series(df[volume_col]) if volume_col in df.columns else pd.Series(1.0, index=df.index)

    out = {}
    bb = bollinger_bands(close)
    for k, v in bb.items():
        out[f"bollinger_{k}"] = v
    out["atr"] = atr(high, low, close)
    out["obv"] = obv(close, volume)
    out["vwap"] = vwap(high, low, close, volume)
    out["rsi"] = rsi(close)
    for k, v in macd(close).items():
        out[f"macd_{k}"] = v
    out["daily_closing_range"] = daily_closing_range(high, low, close)
    out["volume_surge"] = volume_surge(volume)
    return out
