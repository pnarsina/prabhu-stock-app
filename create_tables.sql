-- Create all tables in stockpred database
-- Run: psql -U stockuser -d stockpred -f create_tables.sql

-- Table: prediction_runs
CREATE TABLE IF NOT EXISTS prediction_runs (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMP NOT NULL,
    ticker TEXT NOT NULL,
    as_of_date DATE NOT NULL,
    forecast_days INTEGER NOT NULL,
    close_at_prediction DOUBLE PRECISION,
    fused_p_up DOUBLE PRECISION NOT NULL,
    fused_p_down DOUBLE PRECISION NOT NULL,
    model_stock_p_up DOUBLE PRECISION,
    model_stock_p_down DOUBLE PRECISION,
    model_macro_p_up DOUBLE PRECISION,
    model_macro_p_down DOUBLE PRECISION,
    model_options_futures_p_up DOUBLE PRECISION,
    model_options_futures_p_down DOUBLE PRECISION,
    model_social_p_up DOUBLE PRECISION,
    model_social_p_down DOUBLE PRECISION,
    weights_json TEXT,
    pe_ratio DOUBLE PRECISION,
    peg_ratio DOUBLE PRECISION,
    pb_ratio DOUBLE PRECISION,
    ps_ratio DOUBLE PRECISION,
    eps DOUBLE PRECISION,
    operating_margin DOUBLE PRECISION,
    debt_to_equity DOUBLE PRECISION,
    free_cash_flow DOUBLE PRECISION,
    market_cap DOUBLE PRECISION,
    rsi DOUBLE PRECISION,
    atr DOUBLE PRECISION,
    macd_histogram DOUBLE PRECISION,
    bollinger_squeeze DOUBLE PRECISION,
    volume_surge DOUBLE PRECISION,
    actual_close_date DATE,
    actual_close_price DOUBLE PRECISION,
    actual_return_pct DOUBLE PRECISION,
    outcome_up INTEGER,
    daily_forecast_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_prediction_runs_ticker ON prediction_runs(ticker);
CREATE INDEX IF NOT EXISTS idx_prediction_runs_as_of ON prediction_runs(as_of_date);
CREATE INDEX IF NOT EXISTS idx_prediction_runs_actual ON prediction_runs(actual_close_date);

ALTER TABLE prediction_runs ADD COLUMN IF NOT EXISTS model_tft_p_up DOUBLE PRECISION;
ALTER TABLE prediction_runs ADD COLUMN IF NOT EXISTS model_tft_p_down DOUBLE PRECISION;
ALTER TABLE prediction_runs ADD COLUMN IF NOT EXISTS model_fingpt_p_up DOUBLE PRECISION;
ALTER TABLE prediction_runs ADD COLUMN IF NOT EXISTS model_fingpt_p_down DOUBLE PRECISION;

-- Table: stock_history
CREATE TABLE IF NOT EXISTS stock_history (
    ticker TEXT NOT NULL,
    date DATE NOT NULL,
    open DOUBLE PRECISION,
    high DOUBLE PRECISION,
    low DOUBLE PRECISION,
    close DOUBLE PRECISION,
    adj_close DOUBLE PRECISION,
    volume BIGINT,
    PRIMARY KEY (ticker, date)
);

CREATE INDEX IF NOT EXISTS idx_stock_history_ticker_date ON stock_history(ticker, date);
