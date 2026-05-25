# Stock Probability Prediction App (next-gen)

**This folder is the application root.** All code and future files for this application live here.

Application that takes a **stock ticker** and outputs **probabilities of price going up or down** for the next **10 days**, using **six** model heads with **user-adjustable fusion weights**.

## BMAD Brainstorming

This app was scoped using the **BMAD method** (brainstorming session in `docs/brainstorming-session-2026-02-16.md`).

## Features

- **Input:** Stock ticker symbol.
- **Six models:**
  1. **Stock** — Historical + minute data + fundamentals + indicators; drift/vol from **daily returns** (not raw price levels).
  2. **Macro** — Broader market (FRED + yfinance where configured).
  3. **Options & futures** — Chain metrics + listed/ES futures with **1d/5d returns**; **short interest** from DB only when `SHORT_INTEREST_ENABLED=true`.
  4. **Social** — Reddit / X VADER scores + **text_bundle** for the FinGPT head.
  5. **TFT-style** — Return/macro/options context head; optional `artifacts/tft/tft_params.json` override.
  6. **FinGPT** — HF `sentiment-analysis` when `FIN_GPT_MODEL` + `transformers` are set; else social/keyword fallback; optional `artifacts/fingpt/fingpt_params.json`.
- **Fusion:** Adjust weights for each model in the UI; get final P(up) and P(down).
- **Output:**
  - Today's performance (Open, High, Low, Close, Change %).
  - Historical chart with **50 / 100 / 200-day** moving averages.
  - **Stock metrics** table (all fundamentals).
  - **Breakout/technical indicators** (latest values).
  - **Social sentiment** summary (placeholder until APIs connected).
- **Database (stockspred):** Save each prediction (probabilities + metrics) to **PostgreSQL** (local); backfill actual outcomes and compare predicted vs actual direction (accuracy).

## Database: stockspred (PostgreSQL)

- **Database:** PostgreSQL on localhost. Create the database first, e.g. `createdb stockspred` or `psql -c "CREATE DATABASE stockspred;"`.
- **Connection:** Credentials are loaded from `next-gen/.env`. Copy `.env.example` to `.env` and fill in your values. Example:
  ```
  PGHOST=localhost
  PGPORT=5432
  PGDATABASE=stockpred
  PGUSER=stockuser
  PGPASSWORD=your_password
  ```
- **Tables:**
  - `prediction_runs` — one row per saved prediction: ticker, as_of_date, fused and per-model probabilities (including TFT + FinGPT), weights (JSON), fundamentals, key indicators, and optional actual outcome.
  - `short_interest_daily` — optional cache for short interest (**disabled by default**). Set `SHORT_INTEREST_ENABLED=true` in `.env` after you load data (e.g. `load_short_interest_csv('path.csv')` from `next-gen/`).
  - `stock_history` — cached daily OHLCV (ticker, date, open, high, low, close, adj_close, volume). Historical data is stored here; only new days (delta) are fetched from Yahoo. Minute-level data is always fetched from Yahoo (not cached).
- **Save:** Use the sidebar button *Save prediction to database* after running a prediction.
- **Compare:** Section *Compare predictions vs actuals* lists saved runs that have actuals; use *Backfill actuals* to fetch real close prices and update the table. Accuracy = % of runs where predicted direction matches outcome_up.

## Setup

```bash
# 1. Create PostgreSQL database (once)
createdb stockspred
# Or: psql -U postgres -c "CREATE DATABASE stockspred;"

# 2. Set password if needed (Windows PowerShell)
$env:PGPASSWORD = "yourpassword"

# 3. Install and run app
cd next-gen
pip install -r requirements.txt
streamlit run app.py
```

## Project layout

```
next-gen/
├── app.py              # Streamlit UI
├── config.py           # Forecast days, MA windows, default weights
├── requirements.txt
├── README.md           # This file — app root for all future work
├── docs/
│   └── brainstorming-session-2026-02-16.md
├── data/               # Data fetchers (yfinance, etc.)
│   ├── stock_data.py   # Historical + minute (yfinance)
│   ├── fundamentals.py # P/E, PEG, P/B, P/S, EPS, margins, D/E, FCF
│   ├── indicators.py   # Bollinger, ATR, OBV, VWAP, RSI, MACD, etc.
│   ├── macro.py        # Stub: rates, inflation, employment
│   ├── options_futures.py  # Options chain + futures returns + short interest block
│   ├── short_interest.py   # DB-backed short interest + CSV loader
│   ├── returns.py          # Day-over-day pct return helpers
│   ├── social.py           # Reddit, X + text_bundle for FinGPT
│   # (no DB file; uses PostgreSQL)
├── artifacts/          # Optional JSON overrides (tft_params.json, fingpt_params.json)
├── db/                 # Database layer for stockspred
│   ├── schema.py       # prediction_runs table, insert/update/query
│   ├── short_interest.py
│   ├── historical.py   # stock_history table, cache daily OHLCV, delta fetch
│   └── backfill.py     # Backfill actuals from yfinance
└── models/
    ├── model_stock.py
    ├── model_macro.py
    ├── model_options_futures.py
    ├── model_social.py
    ├── model_tft.py        # TFT-style head (+ optional artifacts/tft/tft_params.json)
    ├── model_fingpt.py     # FinGPT / HF (+ optional artifacts/fingpt/fingpt_params.json)
    └── fusion.py           # Weighted combination (six models)
```

## Next steps (from brainstorming)

- Connect **FRED** (or similar) for macro data and implement Model 2.
- Use **yfinance** option chain or external API for Model 3.
- Integrate **Reddit API** and **X API** (or third-party sentiment) for Model 4.
- Replace Model 1 heuristic with an LSTM/GRU or other ML model trained on the same features.
