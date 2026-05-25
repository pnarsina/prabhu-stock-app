"""
Stock Probability Prediction App — Streamlit UI.
Input: ticker. Output: per-day predicted price and P(reaching) for next 10 days, today's performance,
historical chart with 50/100/200 MA, metrics table, sentiment summary.
"""
# Load .env before any DB-dependent imports
from pathlib import Path
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
except ImportError:
    pass

import traceback
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from config import (
    FORECAST_DAYS,
    MA_WINDOWS,
    SHORT_INTEREST_ENABLED,
    SHOW_STACK_TRACE,
    SOCIAL_CACHE_TTL_SECONDS,
    get_default_fusion_weights,
)
from data import (
    get_historical,
    get_minute_data,
    get_fundamentals,
    compute_indicators,
    get_macro_indicators,
    get_options_futures,
)
from models import (
    predict_stock,
    predict_macro,
    predict_options_futures,
    predict_social,
    predict_tft,
    predict_fingpt,
    fuse_predictions,
)
from models.fusion import MODEL_KEYS
from db import init_db, insert_prediction, get_predictions_with_actuals, get_all_predictions, backfill_actuals
from backtest.holdout import run_holdout_fusion

st.set_page_config(page_title="Stock Probability Predictor", layout="wide")


@st.cache_data(ttl=max(60, SOCIAL_CACHE_TTL_SECONDS), show_spinner=False)
def _cached_social_sentiment(ticker: str):
    from data.social import compute_social_sentiment
    return compute_social_sentiment(ticker)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_macro_indicators():
    return get_macro_indicators()


@st.cache_data(ttl=600, show_spinner=False)
def _cached_options_futures(ticker: str):
    return get_options_futures(ticker)

st.title("Stock Probability Predictor")
st.caption("Enter a ticker to get predicted price and probability of reaching it for each of the next 10 days.")

# Sidebar: ticker and weights
ticker = st.sidebar.text_input("Stock ticker", value="AAPL", max_chars=10).strip().upper()
if not ticker:
    st.info("Enter a ticker symbol in the sidebar.")
    st.stop()

st.sidebar.subheader("Model weights")
_fw = get_default_fusion_weights()
w_stock = st.sidebar.slider("1. Stock (history + metrics + breakout)", 0.0, 1.0, float(_fw["model_stock"]), 0.05)
w_macro = st.sidebar.slider("2. Broader market / macro", 0.0, 1.0, float(_fw["model_macro"]), 0.05)
w_opts = st.sidebar.slider("3. Options & futures", 0.0, 1.0, float(_fw["model_options_futures"]), 0.05)
w_social = st.sidebar.slider("4. Social media sentiment", 0.0, 1.0, float(_fw["model_social"]), 0.05)
w_tft = st.sidebar.slider("5. Temporal fusion (TFT-style)", 0.0, 1.0, float(_fw.get("model_tft", 0.14)), 0.05)
w_fingpt = st.sidebar.slider("6. FinGPT / finance LLM", 0.0, 1.0, float(_fw.get("model_fingpt", 0.12)), 0.05)
weights = {
    "model_stock": w_stock,
    "model_macro": w_macro,
    "model_options_futures": w_opts,
    "model_social": w_social,
    "model_tft": w_tft,
    "model_fingpt": w_fingpt,
}

# Fetch data
with st.spinner("Loading data..."):
    try:
        hist = get_historical(ticker, period="2y")
        minute = get_minute_data(ticker, last_n_days=1)
        fund = get_fundamentals(ticker)
        macro = _cached_macro_indicators()
        opts = _cached_options_futures(ticker)
        social = _cached_social_sentiment(ticker)
    except Exception as e:
        st.error(f"Data error: {e}")
        if SHOW_STACK_TRACE:
            with st.expander("Stack trace"):
                st.code(traceback.format_exc(), language=None)
        st.stop()

if hist is None or hist.empty:
    st.warning(f"No historical data for {ticker}. Check ticker symbol.")
    st.stop()

# Indicators from historical
indicators = compute_indicators(hist)

# Add moving averages to history for display
for w in MA_WINDOWS:
    hist[f"MA_{w}"] = hist["Close"].rolling(window=w).mean()

# ---- Today's performance ----
st.subheader("Today's performance")
today_row = None
if not hist.empty:
    last_date = hist.index[-1]
    last = hist.loc[last_date]
    open_ = last.get("Open", last["Close"])
    close = last["Close"]
    high = last.get("High", close)
    low = last.get("Low", close)
    change = close - open_
    change_pct = (change / open_ * 100) if open_ else 0
    today_row = {
        "Date": pd.Timestamp(last_date).strftime("%Y-%m-%d"),
        "Open": round(open_, 2),
        "High": round(high, 2),
        "Low": round(low, 2),
        "Close": round(close, 2),
        "Change": round(change, 2),
        "Change %": round(change_pct, 2),
    }
if today_row:
    st.dataframe(pd.DataFrame([today_row]), width="stretch", hide_index=True)

# ---- Historical performance with 50 / 100 / 200 MA ----
st.subheader("Historical performance (50 / 100 / 200-day moving averages)")
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist.index, y=hist["Close"], name="Close", line=dict(color="blue")))
for w in MA_WINDOWS:
    col = f"MA_{w}"
    if col in hist.columns:
        fig.add_trace(go.Scatter(x=hist.index, y=hist[col], name=f"MA {w}", line=dict(dash="dash")))
fig.update_layout(height=400, xaxis_title="Date", yaxis_title="Price", legend=dict(orientation="h"))
st.plotly_chart(fig, width="stretch")

# ---- Model predictions ----
st.subheader("10-day forecast: Predicted price & probability of reaching it (per day)")
close_at_pred = float(hist["Close"].iloc[-1])
pred_stock = predict_stock(hist, minute, fund, indicators, FORECAST_DAYS)
pred_macro = predict_macro(macro, FORECAST_DAYS, last_close=close_at_pred)
pred_opts = predict_options_futures(opts, FORECAST_DAYS, last_close=close_at_pred)
pred_social = predict_social(social, FORECAST_DAYS, last_close=close_at_pred)
pred_tft = predict_tft(hist, macro, opts, FORECAST_DAYS, last_close=close_at_pred)
tb = social.get("text_bundle") if isinstance(social.get("text_bundle"), str) else ""
pred_fingpt = predict_fingpt(tb, social, FORECAST_DAYS, last_close=close_at_pred)
predictions = {
    "model_stock": pred_stock,
    "model_macro": pred_macro,
    "model_options_futures": pred_opts,
    "model_social": pred_social,
    "model_tft": pred_tft,
    "model_fingpt": pred_fingpt,
}
fused = fuse_predictions(predictions, weights, FORECAST_DAYS, last_close=close_at_pred)

_MODEL_CHART_LABELS = {
    "model_stock": "Stock",
    "model_macro": "Macro",
    "model_options_futures": "Options / futures",
    "model_social": "Social",
    "model_tft": "TFT-style",
    "model_fingpt": "FinGPT",
}
_MODEL_CHART_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
)

# Per-day table
daily = fused.get("daily_forecast") or []
if daily:
    df_daily = pd.DataFrame(daily)
    df_daily["P(reaching) %"] = (df_daily["p_reaching"] * 100).round(1)
    st.dataframe(
        df_daily[["day", "predicted_price", "P(reaching) %"]].rename(columns={"day": "Day", "predicted_price": "Predicted price"}),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Per-model vs fusion — predicted price path")
    st.caption(
        "Solid traces: each model’s predicted close by day. **Fusion** combines them with your sidebar weights."
    )
    fig_cmp = go.Figure()
    for i, key in enumerate(MODEL_KEYS):
        pred = predictions.get(key) or {}
        dd = pred.get("daily_forecast") or []
        if not dd:
            continue
        xs = [int(d.get("day", 0)) for d in dd]
        ys = [d.get("predicted_price") for d in dd]
        col = _MODEL_CHART_COLORS[i % len(_MODEL_CHART_COLORS)]
        fig_cmp.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                name=_MODEL_CHART_LABELS.get(key, key),
                mode="lines+markers",
                line=dict(color=col, width=2),
                marker=dict(size=5),
            )
        )
    fig_cmp.add_trace(
        go.Scatter(
            x=df_daily["day"],
            y=df_daily["predicted_price"],
            name="Fusion (weighted)",
            mode="lines+markers",
            line=dict(color="black", width=3),
            marker=dict(size=7, symbol="diamond", line=dict(width=1, color="white")),
        )
    )
    fig_cmp.add_hline(
        y=close_at_pred,
        line_dash="dash",
        line_color="gray",
        annotation_text="Last close",
        annotation_position="right",
    )
    fig_cmp.update_layout(
        height=440,
        xaxis_title="Forecast day",
        yaxis_title="Predicted price ($)",
        xaxis=dict(dtick=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
        margin=dict(t=80),
    )
    st.plotly_chart(fig_cmp, width="stretch")

    fused_by_day = {int(r["day"]): float(r["predicted_price"]) for r in daily if r.get("day") is not None}
    fig_diff = go.Figure()
    for i, key in enumerate(MODEL_KEYS):
        pred = predictions.get(key) or {}
        dd = pred.get("daily_forecast") or []
        if not dd or not fused_by_day:
            continue
        xs: list[int] = []
        ys: list[float] = []
        for d in dd:
            day = d.get("day")
            mp = d.get("predicted_price")
            fp = fused_by_day.get(int(day)) if day is not None else None
            if mp is None or fp is None:
                continue
            xs.append(int(day))
            ys.append(float(mp) - float(fp))
        if not xs:
            continue
        col = _MODEL_CHART_COLORS[i % len(_MODEL_CHART_COLORS)]
        fig_diff.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                name=_MODEL_CHART_LABELS.get(key, key),
                mode="lines+markers",
                line=dict(color=col, width=2),
                marker=dict(size=5),
            )
        )
    fig_diff.add_hline(y=0, line_dash="dot", line_color="black", annotation_text="Fusion", annotation_position="right")
    fig_diff.update_layout(
        height=360,
        title="Difference vs fusion ($) — model minus fused predicted price",
        xaxis_title="Forecast day",
        yaxis_title="Δ Price ($)",
        xaxis=dict(dtick=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
        margin=dict(t=80),
    )
    st.plotly_chart(fig_diff, width="stretch")

# ---- Holdout backtest: last N trading days vs fusion forecast ----
st.subheader(f"Backtest: fusion vs last {FORECAST_DAYS} trading days (held out)")
st.caption(
    f"Train on all history except the last {FORECAST_DAYS} closes; fuse models with your sidebar weights; "
    "compare each day's fused predicted close to the realized close. "
    "Macro is as-of the cutoff date; social is neutral; options use a realized-vol proxy (same as weight calibration)."
)
holdout_result = run_holdout_fusion(hist, weights, FORECAST_DAYS)
if holdout_result is None:
    st.info(
        f"Need at least {FORECAST_DAYS + 55} trading days of history for this backtest. "
        "Try a longer period or a more liquid ticker."
    )
else:
    hrows = holdout_result["rows"]
    hdf = pd.DataFrame(hrows)
    hm = holdout_result["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("MAE ($)", f"{hm['mae']:.2f}")
    with c2:
        st.metric("RMSE ($)", f"{hm['rmse']:.2f}")
    with c3:
        st.metric("MAPE (%)", f"{hm['mape_pct']:.1f}")
    with c4:
        st.metric(
            f"Direction (day {FORECAST_DAYS})",
            "Correct" if hm["direction_correct"] else "Wrong",
            help=(
                f"Predicted day-{FORECAST_DAYS} close vs anchor ${holdout_result['anchor_close']:.2f} "
                f"({hm['pred_day_n_close']:.2f}) vs actual ({hm['actual_day_n_close']:.2f})"
            ),
        )
    st.caption(
        f"Cutoff (as-of): **{holdout_result['as_of_date']}** · anchor close **${holdout_result['anchor_close']:.2f}** · "
        f"holdout window **{holdout_result['holdout_start']}** → **{holdout_result['holdout_end']}**"
    )
    fig_hold = go.Figure()
    fig_hold.add_trace(
        go.Scatter(
            x=hdf["date"],
            y=hdf["actual_close"],
            name="Actual close",
            mode="lines+markers",
            line=dict(color="#1f77b4", width=2.5),
            marker=dict(size=7),
        )
    )
    fig_hold.add_trace(
        go.Scatter(
            x=hdf["date"],
            y=hdf["predicted_close"],
            name="Fusion predicted close",
            mode="lines+markers",
            line=dict(color="#d62728", width=2.5, dash="dash"),
            marker=dict(size=7, symbol="diamond"),
        )
    )
    fig_hold.add_hline(
        y=holdout_result["anchor_close"],
        line_dash="dot",
        line_color="gray",
        annotation_text="Anchor (last train close)",
        annotation_position="left",
    )
    fig_hold.update_layout(
        height=420,
        xaxis_title="Date",
        yaxis_title="Close ($)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        hovermode="x unified",
        margin=dict(t=60),
    )
    st.plotly_chart(fig_hold, width="stretch")
    st.dataframe(
        hdf.rename(
            columns={
                "date": "Date",
                "day": "Day",
                "actual_close": "Actual",
                "predicted_close": "Predicted",
                "error": "Error ($)",
                "error_pct": "Error %",
            }
        ),
        width="stretch",
        hide_index=True,
    )

# Summary (from day 10)
st.caption("Summary (Day 10):")
day10 = daily[-1] if daily else {}
st.metric("Predicted price (Day 10)", f"${day10.get('predicted_price', 0):.2f}" if day10 else "—")
st.metric("P(reaching Day 10 price)", f"{day10.get('p_reaching', 0)*100:.1f}%" if day10 else "—")
st.metric("Direction (P up)", f"{fused.get('p_up', 0.5)*100:.1f}%")

with st.expander("Per-model Day 10 summary"):
    for k, v in fused.get("per_model", {}).items():
        pp = v.get("predicted_price")
        pr = v.get("p_reaching")
        w = fused.get("weights_used", {}).get(k, 0)
        if pp is not None and pr is not None:
            st.write(f"**{k}**: price={pp:.2f}, P(reaching)={pr*100:.1f}%  (weight={w:.2f})")
        else:
            st.write(f"**{k}** (weight={w:.2f})")

# ---- Save to database ----
init_db()
as_of_date = pd.Timestamp(hist.index[-1]).strftime("%Y-%m-%d")
if st.sidebar.button("Save prediction to database"):
    try:
        row_id = insert_prediction(
            ticker=ticker,
            as_of_date=as_of_date,
            close_at_prediction=close_at_pred,
            fused=fused,
            weights=weights,
            fundamentals=fund,
            indicators=indicators,
            forecast_days=FORECAST_DAYS,
        )
        st.sidebar.success(f"Saved as run id {row_id}")
    except Exception as e:
        st.sidebar.error(f"Save failed: {e}")
        if SHOW_STACK_TRACE:
            with st.expander("Stack trace"):
                st.code(traceback.format_exc(), language=None)

# ---- Stock metrics table ----
st.subheader("Stock metrics")
fund_display = [
    ("P/E Ratio", fund.get("pe_ratio")),
    ("PEG Ratio", fund.get("peg_ratio")),
    ("P/B Ratio", fund.get("pb_ratio")),
    ("P/S Ratio", fund.get("ps_ratio")),
    ("EPS", fund.get("eps")),
    ("Operating Margin", fund.get("operating_margin")),
    ("Debt to Equity", fund.get("debt_to_equity")),
    ("Free Cash Flow", fund.get("free_cash_flow")),
    ("Market Cap", fund.get("market_cap")),
]
rows = []
for name, val in fund_display:
    if val is not None:
        if isinstance(val, float) and 0 < abs(val) < 1e-3:
            val_str = f"{val:.6f}"
        elif isinstance(val, (int, float)) and val >= 1e9:
            val_str = f"{val/1e9:.2f}B"
        else:
            val_str = str(val)
        rows.append({"Metric": name, "Value": val_str})
if rows:
    st.dataframe(pd.DataFrame(rows).astype(str), width="stretch", hide_index=True)
else:
    st.caption("No fundamental data available for this ticker.")

# ---- Breakout indicators (last values) ----
st.subheader("Breakout / technical indicators (latest)")
ind_rows = []
for name, ser in indicators.items():
    if isinstance(ser, pd.Series) and ser.last_valid_index() is not None:
        ind_rows.append({"Indicator": name, "Value": round(ser.dropna().iloc[-1], 4)})
if ind_rows:
    st.dataframe(pd.DataFrame(ind_rows).astype(str), width="stretch", hide_index=True)
else:
    st.caption("No indicators computed.")

# ---- Macro & broad market (FRED + yfinance) ----
st.subheader("Macro & broad market indicators")
macro_rows = [
    ("Fed funds effective (DFF)", macro.get("fed_funds_rate")),
    ("10Y Treasury % (DGS10)", macro.get("treasury_10y")),
    ("Yield curve 10Y−2Y (T10Y2Y)", macro.get("yield_curve_10y2y")),
    ("Unemployment % (UNRATE)", macro.get("unemployment_rate")),
    ("CPI YoY % (CPIAUCSL)", macro.get("cpi_yoy_pct")),
    ("VIX (^VIX)", macro.get("vix")),
    ("SPY 20-trading-day return %", macro.get("spy_20d_return_pct")),
    ("Data sources", macro.get("source")),
]
mr_display = []
for label, val in macro_rows:
    if label == "Data sources":
        mr_display.append({"Indicator": label, "Value": val if val else "—"})
        continue
    if val is None:
        mr_display.append({"Indicator": label, "Value": "—"})
    elif isinstance(val, (int, float)):
        mr_display.append({"Indicator": label, "Value": f"{val:.4f}" if abs(val) < 1000 else f"{val:.2f}"})
    else:
        mr_display.append({"Indicator": label, "Value": str(val)})
st.dataframe(pd.DataFrame(mr_display), width="stretch", hide_index=True)
if macro.get("as_of_fred"):
    st.caption(f"Latest FRED observation dates include: {macro.get('as_of_fred')}")
if macro.get("notes"):
    with st.expander("Macro data notes"):
        for n in macro["notes"]:
            st.caption(n)
m2s, m2d = pred_macro.get("macro_regime_score"), pred_macro.get("daily_drift")
if m2s is not None:
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Model 2: macro regime score", f"{m2s:+.3f}", help="Heuristic −1…+1; used for drift and P(reaching).")
    with c2:
        st.metric("Model 2: implied daily drift", f"{m2d:+.5f}" if m2d is not None else "—", help="Applied to predicted price path vs last close.")

# ---- Options & futures (per ticker + index context) ----
st.subheader("Options & futures context")
opt_rows = [
    ("Options available", "Yes" if opts.get("options_available") else "No"),
    ("Nearest expiry", opts.get("nearest_expiration")),
    ("Second expiry (if used)", opts.get("second_expiration")),
    ("Underlying (spot)", opts.get("underlying_price")),
    ("Underlying 1d return %", opts.get("underlying_return_1d_pct")),
    ("Put/call volume ratio", opts.get("put_call_volume_ratio")),
    ("Put/call OI ratio", opts.get("put_call_oi_ratio")),
    ("ATM implied vol (nearest expiry)", opts.get("atm_implied_volatility")),
    ("IV skew (put − call, OTM slice)", opts.get("iv_skew_put_minus_call")),
    ("Total option volume", opts.get("total_option_volume")),
    ("Total OI (calls + puts)", opts.get("total_open_interest")),
    ("Listed future (symbol)", (opts.get("listed_future") or {}).get("symbol")),
    ("Listed future 1d return %", (opts.get("listed_future") or {}).get("return_1d_pct")),
    ("Listed future 5d return %", (opts.get("listed_future") or {}).get("return_5d_pct")),
    ("ES=F proxy 1d return %", (opts.get("equity_index_future_proxy") or {}).get("return_1d_pct")),
    ("ES=F proxy 5d return %", (opts.get("equity_index_future_proxy") or {}).get("return_5d_pct")),
]
if SHORT_INTEREST_ENABLED:
    opt_rows.extend(
        [
            ("Short interest % float", (opts.get("short_interest") or {}).get("short_interest_pct_float")),
            ("Days to cover", (opts.get("short_interest") or {}).get("days_to_cover")),
            ("Short interest as-of", (opts.get("short_interest") or {}).get("as_of_date")),
        ]
    )
opt_rows.extend(
    [
        ("Futures summary", opts.get("futures_related")),
        ("Data source", opts.get("source")),
    ]
)
or_display = []
for label, val in opt_rows:
    if val is None or val == "":
        or_display.append({"Field": label, "Value": "—"})
    elif isinstance(val, float):
        or_display.append({"Field": label, "Value": f"{val:.4f}"})
    else:
        or_display.append({"Field": label, "Value": str(val)})
st.dataframe(pd.DataFrame(or_display), width="stretch", hide_index=True)
if opts.get("notes"):
    with st.expander("Options/futures data notes"):
        for n in opts["notes"]:
            st.caption(n)
m3s, m3d = pred_opts.get("options_futures_score"), pred_opts.get("daily_drift")
if m3s is not None:
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Model 3: options/futures score", f"{m3s:+.3f}", help="Heuristic −1…+1 from chain + futures context.")
    with c2:
        st.metric("Model 3: implied daily drift", f"{m3d:+.5f}" if m3d is not None else "—", help="Applied to Model 3 price path vs last close.")

m5d, m5n = pred_tft.get("daily_drift"), pred_tft.get("note")
c1, c2 = st.columns(2)
with c1:
    st.metric("Model 5 (TFT): daily drift", f"{m5d:+.5f}" if m5d is not None else "—", help=str(m5n or ""))
with c2:
    st.caption(f"Model 5: {m5n or 'TFT-style head'}")

m6d, m6n = pred_fingpt.get("daily_drift"), pred_fingpt.get("note")
c1, c2 = st.columns(2)
with c1:
    st.metric("Model 6 (FinGPT): daily drift", f"{m6d:+.5f}" if m6d is not None else "—", help=str(m6n or ""))
with c2:
    st.caption(f"Model 6: {m6n or 'FinGPT head'}")

# ---- Sentiment summary ----
st.subheader("Social media sentiment")
sc1, sc2, sc3 = st.columns(3)
with sc1:
    rs = social.get("reddit_score")
    rn = social.get("reddit_post_count") or 0
    st.metric("Reddit (VADER)", f"{rs:+.2f}" if rs is not None else "—", delta=f"{rn} posts" if rn else None)
with sc2:
    ts = social.get("twitter_score")
    tn = social.get("twitter_post_count") or 0
    st.metric("X / Twitter (VADER)", f"{ts:+.2f}" if ts is not None else "—", delta=f"{tn} tweets" if tn else None)
with sc3:
    cs = social.get("combined_score")
    st.metric(
        "Combined",
        f"{cs:+.2f}" if cs is not None else "—",
        help=f"Sentiment label: {social.get('combined_sentiment', 'neutral')}",
    )
st.write(social.get("summary", "No sentiment data available."))
if social.get("errors"):
    with st.expander("Social API notes"):
        for e in social["errors"]:
            st.caption(e)

st.sidebar.caption(
    "Weights are normalized to sum to 1 across six models: Stock, Macro, Options, Social, TFT-style, FinGPT."
)

# ---- Compare predictions vs actuals ----
st.subheader("Compare predictions vs actuals")
st.caption("Predictions saved to the database can be compared with actual price movement after the forecast window.")
if st.button("Backfill actuals (fetch real outcomes from market data)"):
    try:
        with st.spinner("Backfilling..."):
            updated = backfill_actuals(FORECAST_DAYS)
        st.success(f"Updated {len(updated)} prediction(s) with actual outcomes.")
    except Exception as e:
        st.error(f"Backfill failed: {e}")
        if SHOW_STACK_TRACE:
            with st.expander("Stack trace"):
                st.code(traceback.format_exc(), language=None)
comparison = get_predictions_with_actuals(ticker=None, limit=200)
if comparison:
    df = pd.DataFrame(comparison)
    df["predicted_up"] = (df["fused_p_up"] > 0.5).astype(int)
    df["correct"] = (df["predicted_up"] == df["outcome_up"]).astype(int)
    display_cols = [
        "ticker", "as_of_date", "fused_p_up", "fused_p_down",
        "actual_close_date", "actual_return_pct", "outcome_up", "predicted_up", "correct",
    ]
    st.dataframe(df[[c for c in display_cols if c in df.columns]], width="stretch", hide_index=True)
    if "correct" in df.columns:
        acc = df["correct"].mean() * 100
        st.metric("Accuracy (predicted direction vs actual)", f"{acc:.1f}%")
else:
    st.info("No predictions with actual outcomes yet. Save predictions, then run Backfill actuals after enough time has passed.")
