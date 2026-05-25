"""
Grid-search optimal fusion weights over a recent trading window.

Uses existing ``predict_*`` and ``fuse_predictions``. For each (ticker, as-of date)
with a full forward window, builds:
  - Stock + indicators from history truncated to that date
  - Macro from ``get_macro_indicators(as_of_date)`` (Yahoo VIX/SPY slice; no FRED vintage)
  - Options/futures: realized-vol proxy from price history + ES=F 5d return as of date
  - Social: neutral (no historical social feed)

Results are stored in ``fusion_weight_calibration`` with ``run_date``.

CLI (from ``next-gen``)::

    python -m backtest.calibrate --tickers AAPL,MSFT --trading-days 21
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import pandas as pd

from config import FORECAST_DAYS
from data.indicators import compute_indicators
from data.macro import get_macro_indicators
from data.returns import pct_return_1d
from data.stock_data import get_historical
from db.fusion_calibration import insert_fusion_weight_calibration
from models.fusion import fuse_predictions
from models.model_macro import predict_macro
from models.model_fingpt import predict_fingpt
from models.model_options_futures import predict_options_futures
from models.model_social import predict_social
from models.model_stock import predict_stock
from models.model_tft import predict_tft


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
    except ImportError:
        pass


def _neutral_social() -> Dict[str, Any]:
    return {
        "combined_score": 0.0,
        "reddit_score": None,
        "twitter_score": None,
        "combined_sentiment": "neutral",
        "summary": "Backtest: neutral social (no historical sentiment).",
        "errors": [],
    }


def _es_five_day_proxy_asof(as_of: pd.Timestamp) -> Optional[Dict[str, Any]]:
    try:
        import yfinance as yf
    except ImportError:
        return None
    ts = pd.Timestamp(as_of).tz_localize(None).normalize()
    start = ts - pd.Timedelta(days=45)
    try:
        h = yf.Ticker("ES=F").history(
            start=start, end=ts + pd.Timedelta(days=1), interval="1d", auto_adjust=True
        )
        if h is None or h.empty or "Close" not in h.columns:
            return None
        h = h[h.index <= ts]
        if len(h) < 6:
            return None
        close = h["Close"].astype(float)
        last = float(close.iloc[-1])
        prev = float(close.iloc[-6])
        ret5 = (last / prev - 1.0) * 100.0 if prev > 0 else None
        ret1 = pct_return_1d(close)
        return {
            "symbol": "ES=F",
            "last_close": last,
            "return_1d_pct": ret1,
            "return_5d_pct": ret5,
        }
    except Exception:
        return None


def _options_proxy_asof(hist_slice: pd.DataFrame, as_of: pd.Timestamp) -> Dict[str, Any]:
    """Feeds Model 3 during backtests (no historical option chain in yfinance)."""
    es = _es_five_day_proxy_asof(as_of)
    rv = None
    und_ret1 = None
    if hist_slice is not None and not hist_slice.empty and "Close" in hist_slice.columns:
        close = hist_slice["Close"].astype(float)
        und_ret1 = pct_return_1d(close)
        rets = close.pct_change().dropna()
        tail = rets.iloc[-21:] if len(rets) >= 5 else rets
        if len(tail) >= 3:
            sd = float(tail.std())
            if sd and sd > 0:
                rv = min(1.5, max(0.06, sd * (252.0**0.5)))
    if rv is None:
        rv = 0.25
    return {
        "options_available": True,
        "nearest_expiration": None,
        "underlying_price": float(hist_slice["Close"].iloc[-1]) if len(hist_slice) else None,
        "underlying_return_1d_pct": und_ret1,
        "put_call_volume_ratio": 1.0,
        "put_call_oi_ratio": 1.0,
        "atm_implied_volatility": rv,
        "iv_skew_put_minus_call": None,
        "total_option_volume": None,
        "total_open_interest": None,
        "listed_future": None,
        "equity_index_future_proxy": es,
        "implied_volatility": rv,
        "put_call_ratio": 1.0,
        "open_interest": None,
        "futures_related": "backtest: realized-vol proxy + ES=F context",
        "source": "backtest_proxy",
        "notes": ["Synthetic options surface from realized volatility; not a traded IV."],
        "short_interest": {},
    }


def _iter_weights(grid_step: float) -> Generator[Dict[str, float], None, None]:
    n = int(round(1.0 / grid_step))
    if n < 1:
        n = 1
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                for d in range(n + 1 - a - b - c):
                    for e in range(n + 1 - a - b - c - d):
                        f = n - a - b - c - d - e
                        yield {
                            "model_stock": a / n,
                            "model_macro": b / n,
                            "model_options_futures": c / n,
                            "model_social": d / n,
                            "model_tft": e / n,
                            "model_fingpt": f / n,
                        }


def _score_weights(
    samples: List[Dict[str, Any]],
    weights: Dict[str, float],
    forecast_days: int,
) -> Tuple[float, float]:
    """Return (directional accuracy, mean Brier for p_up vs binary outcome)."""
    if not samples:
        return 0.0, 1.0
    correct = 0
    brier = 0.0
    for s in samples:
        fused = fuse_predictions(
            s["predictions"],
            weights,
            forecast_days,
            last_close=float(s["last_close"]),
        )
        p_up = float(fused.get("p_up") or 0.5)
        y = float(s["outcome_up"])
        pred_up = 1 if p_up > 0.5 else 0
        if pred_up == int(y):
            correct += 1
        brier += (p_up - y) ** 2
    n = len(samples)
    return correct / n, brier / n


def _position_on_or_before(hist: pd.DataFrame, d: pd.Timestamp) -> Optional[int]:
    """Last row index with date on or before ``d`` (``hist`` sorted ascending)."""
    if hist is None or hist.empty:
        return None
    ix = int(hist.index.searchsorted(d, side="right")) - 1
    if ix < 0:
        return None
    return ix


def _build_samples(
    tickers: List[str],
    eval_dates: List[pd.Timestamp],
    forecast_days: int,
    min_history_rows: int = 55,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    eval_dates: ascending list of as-of timestamps (date) to score.
    """
    histories: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        df = get_historical(t, period="2y")
        if df is None or df.empty:
            raise ValueError(f"No history for {t}")
        df = df.sort_index()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        histories[t] = df

    macro_cache: Dict[str, Dict[str, Any]] = {}
    samples: List[Dict[str, Any]] = []
    skipped: Dict[str, int] = {"no_row": 0, "short_forward": 0, "short_hist": 0}

    for D in eval_dates:
        d_key = str(D.date())
        if d_key not in macro_cache:
            macro_cache[d_key] = get_macro_indicators(as_of_date=D)
        macro = macro_cache[d_key]

        for t in tickers:
            hist = histories[t]
            pos = _position_on_or_before(hist, D)
            if pos is None:
                skipped["no_row"] += 1
                continue

            if pos < min_history_rows:
                skipped["short_hist"] += 1
                continue
            if pos + forecast_days >= len(hist):
                skipped["short_forward"] += 1
                continue

            hist_slice = hist.iloc[: pos + 1].copy()
            close0 = float(hist_slice["Close"].iloc[-1])
            close_h = float(hist["Close"].iloc[pos + forecast_days])
            outcome_up = 1 if close_h > close0 else 0

            indicators = compute_indicators(hist_slice)
            minute_empty = pd.DataFrame()
            fund_empty: Dict[str, Any] = {}
            pred_stock = predict_stock(
                hist_slice, minute_empty, fund_empty, indicators, forecast_days
            )
            pred_macro = predict_macro(macro, forecast_days, last_close=close0)
            opts = _options_proxy_asof(hist_slice, D)
            pred_opts = predict_options_futures(opts, forecast_days, last_close=close0)
            pred_social = predict_social(_neutral_social(), forecast_days, last_close=close0)
            pred_tft = predict_tft(hist_slice, macro, opts, forecast_days, last_close=close0)
            pred_fingpt = predict_fingpt(
                "",
                _neutral_social(),
                forecast_days,
                last_close=close0,
            )

            samples.append(
                {
                    "ticker": t,
                    "as_of": d_key,
                    "last_close": close0,
                    "outcome_up": outcome_up,
                    "predictions": {
                        "model_stock": pred_stock,
                        "model_macro": pred_macro,
                        "model_options_futures": pred_opts,
                        "model_social": pred_social,
                        "model_tft": pred_tft,
                        "model_fingpt": pred_fingpt,
                    },
                }
            )

    meta = {
        "macro_cache_size": len(macro_cache),
        "skipped": skipped,
        "n_tickers": len(tickers),
    }
    return samples, meta


def _eval_trading_dates(
    tickers: List[str],
    trading_days: int,
    forecast_days: int,
) -> List[pd.Timestamp]:
    """Last ``trading_days`` dates from overlapping history with enough warmup and forward bars."""
    MIN_WARMUP = 55
    histories: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        h = get_historical(t, period="2y")
        if h is None or h.empty:
            raise ValueError(f"No history for {t}")
        h = h.sort_index()
        h.index = pd.to_datetime(h.index).tz_localize(None)
        histories[t] = h

    common = sorted(set.intersection(*[set(histories[t].index) for t in tickers]))
    if not common:
        raise ValueError("No overlapping trading dates across tickers.")

    valid: List[pd.Timestamp] = []
    for D in common:
        dts = pd.Timestamp(D).normalize()
        if dts.tzinfo is not None:
            dts = dts.tz_convert("UTC").tz_localize(None)
        ok = True
        for t in tickers:
            h = histories[t]
            p = _position_on_or_before(h, dts)
            if p is None or p < MIN_WARMUP or p + forecast_days >= len(h):
                ok = False
                break
        if ok:
            valid.append(dts)

    if len(valid) < trading_days:
        raise ValueError(
            f"Only {len(valid)} usable overlapping dates (need {trading_days}). "
            "Try fewer tickers, a shorter --trading-days window, or ensure 2y history exists."
        )
    return valid[-trading_days:]


def run_calibration(
    tickers: List[str],
    trading_days: int = 21,
    forecast_days: int = FORECAST_DAYS,
    grid_step: float = 0.1,
    persist: bool = True,
) -> Dict[str, Any]:
    """
    Run grid search; optionally persist best row to ``fusion_weight_calibration``.

    ``trading_days``: number of **overlapping** as-of dates (per ticker) at end of sample.
    """
    _load_env()
    tickers = [t.strip().upper() for t in tickers if t.strip()]
    if not tickers:
        raise ValueError("tickers list is empty")

    eval_dates = _eval_trading_dates(tickers, trading_days, forecast_days)
    samples, meta = _build_samples(tickers, eval_dates, forecast_days)

    if not samples:
        raise ValueError("No calibration samples built; check data and parameters.")

    eval_start = min(s["as_of"] for s in samples)
    eval_end = max(s["as_of"] for s in samples)

    best_w: Optional[Dict[str, float]] = None
    best_acc = -1.0
    best_brier = 999.0
    grid_count = 0
    for w in _iter_weights(grid_step):
        grid_count += 1
        acc, br = _score_weights(samples, w, forecast_days)
        if acc > best_acc or (acc == best_acc and br < best_brier):
            best_acc, best_brier, best_w = acc, br, w

    assert best_w is not None
    details = {
        "grid_points": grid_count,
        "meta": meta,
        "best_weights": best_w,
        "accuracy": best_acc,
        "mean_brier": best_brier,
        "forecast_days": forecast_days,
    }

    run_id = None
    if persist:
        run_id = insert_fusion_weight_calibration(
            tickers=tickers,
            eval_start_date=eval_start,
            eval_end_date=eval_end,
            trading_days=trading_days,
            forecast_days=forecast_days,
            grid_step=grid_step,
            n_samples=len(samples),
            accuracy=best_acc,
            mean_brier=best_brier,
            weights=best_w,
            details=details,
        )

    return {
        "run_id": run_id,
        "weights": best_w,
        "accuracy": best_acc,
        "mean_brier": best_brier,
        "n_samples": len(samples),
        "eval_start_date": eval_start,
        "eval_end_date": eval_end,
        "details": details,
    }


def main(argv: Optional[List[str]] = None) -> None:
    _load_env()
    p = argparse.ArgumentParser(description="Calibrate fusion weights (grid search + DB row).")
    p.add_argument(
        "--tickers",
        type=str,
        default="AAPL,MSFT",
        help="Comma-separated tickers (overlapping calendar required).",
    )
    p.add_argument("--trading-days", type=int, default=21, help="As-of dates in window (~1 month).")
    p.add_argument("--forecast-days", type=int, default=FORECAST_DAYS, help="Horizon (must match app).")
    p.add_argument("--grid-step", type=float, default=0.1, help="Weight grid step (sum to 1).")
    p.add_argument("--no-save", action="store_true", help="Do not write to PostgreSQL.")
    args = p.parse_args(argv)
    tickers = [x.strip() for x in args.tickers.split(",") if x.strip()]
    out = run_calibration(
        tickers=tickers,
        trading_days=args.trading_days,
        forecast_days=args.forecast_days,
        grid_step=args.grid_step,
        persist=not args.no_save,
    )
    print(json.dumps({k: v for k, v in out.items() if k != "details"}, indent=2))
    if out.get("run_id"):
        print(f"Saved fusion_weight_calibration id={out['run_id']} run_date=UTC now")


if __name__ == "__main__":
    main()
