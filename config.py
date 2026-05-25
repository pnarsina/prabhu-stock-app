"""
Configuration for Stock Probability Prediction App.
Weights are default model weights (user can override in UI).
Loads DB credentials from .env (see .env.example).
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(_env_path, override=True)
except ImportError:
    pass


def _env_bool(key: str, default: bool = False) -> bool:
    return os.environ.get(key, str(default).lower()).lower() in ("true", "1", "yes")


from dataclasses import dataclass
from typing import List

# Number of days to predict
FORECAST_DAYS = 10

# Database: PostgreSQL (local). Loaded from .env; fallback defaults.
PG_HOST = os.environ.get("PGHOST", "localhost")
PG_PORT = int(os.environ.get("PGPORT", "5432"))
PG_DATABASE = os.environ.get("PGDATABASE", "stockpred")
PG_USER = os.environ.get("PGUSER", "stockuser")
_raw_pw = os.environ.get("PGPASSWORD", "") or ""
PG_PASSWORD = _raw_pw.strip().strip('"').strip("'")


SHOW_STACK_TRACE = os.environ.get("SHOW_STACK_TRACE", "false").lower() in ("true", "1", "yes")


def get_pg_dsn() -> str:
    return f"host={PG_HOST} port={PG_PORT} dbname={PG_DATABASE} user={PG_USER} password={PG_PASSWORD}"


# Social: Reddit (PRAW) and X (Twitter API v2 bearer)
SOCIAL_REDDIT_ENABLED = _env_bool("SOCIAL_REDDIT_ENABLED", True)
SOCIAL_TWITTER_ENABLED = _env_bool("SOCIAL_TWITTER_ENABLED", False)
REDDIT_CLIENT_ID = (os.environ.get("REDDIT_CLIENT_ID") or "").strip()
REDDIT_CLIENT_SECRET = (os.environ.get("REDDIT_CLIENT_SECRET") or "").strip()
REDDIT_USER_AGENT = (os.environ.get("REDDIT_USER_AGENT") or "stockpred-app/1.0").strip()
REDDIT_USERNAME = (os.environ.get("REDDIT_USERNAME") or "").strip()
REDDIT_PASSWORD = (os.environ.get("REDDIT_PASSWORD") or "").strip()
# Multi-subreddit search: plus-separated names (no spaces)
SOCIAL_REDDIT_SUBREDDITS = (os.environ.get("SOCIAL_REDDIT_SUBREDDITS") or "stocks+investing+wallstreetbets").strip()
SOCIAL_REDDIT_MAX_POSTS = int(os.environ.get("SOCIAL_REDDIT_MAX_POSTS", "25"))
SOCIAL_REDDIT_TIME_FILTER = (os.environ.get("SOCIAL_REDDIT_TIME_FILTER") or "week").strip()

TWITTER_BEARER_TOKEN = (os.environ.get("TWITTER_BEARER_TOKEN") or "").strip()
SOCIAL_TWITTER_MAX_RESULTS = int(os.environ.get("SOCIAL_TWITTER_MAX_RESULTS", "25"))
# Cache TTL for social API responses (seconds); used by Streamlit cache in app.py
SOCIAL_CACHE_TTL_SECONDS = int(os.environ.get("SOCIAL_CACHE_TTL_SECONDS", "600"))

# FRED (https://fred.stlouisfed.org/docs/api/api_key.html) — optional; macro still uses yfinance without it
FRED_API_KEY = (os.environ.get("FRED_API_KEY") or "").strip()

# FinGPT / Hugging Face: optional model id for ``predict_fingpt`` (requires transformers + torch)
FIN_GPT_MODEL = (os.environ.get("FIN_GPT_MODEL") or "").strip()

# Short interest: off until you have data; set SHORT_INTEREST_ENABLED=true after loading CSV / DB rows
SHORT_INTEREST_ENABLED = _env_bool("SHORT_INTEREST_ENABLED", False)
# Optional CSV path to bulk-load into DB (see data.short_interest.load_short_interest_csv)
SHORT_INTEREST_CSV = (os.environ.get("SHORT_INTEREST_CSV") or "").strip()


MA_WINDOWS = [50, 100, 200]

DEFAULT_WEIGHTS = {
    "model_stock": 0.28,
    "model_macro": 0.18,
    "model_options_futures": 0.16,
    "model_social": 0.12,
    "model_tft": 0.14,
    "model_fingpt": 0.12,
}


def get_default_fusion_weights() -> dict:
    """
    Fusion sidebar defaults: latest row from ``fusion_weight_calibration`` if present,
    else ``DEFAULT_WEIGHTS``. Requires PostgreSQL for calibrated values.
    """
    try:
        from db.fusion_calibration import fetch_latest_optimal_weights

        w = fetch_latest_optimal_weights()
        if w:
            return {
                "model_stock": float(w["model_stock"]),
                "model_macro": float(w["model_macro"]),
                "model_options_futures": float(w["model_options_futures"]),
                "model_social": float(w["model_social"]),
                "model_tft": float(w.get("model_tft", DEFAULT_WEIGHTS["model_tft"])),
                "model_fingpt": float(w.get("model_fingpt", DEFAULT_WEIGHTS["model_fingpt"])),
            }
    except Exception:
        pass
    return dict(DEFAULT_WEIGHTS)


@dataclass
class AppConfig:
    forecast_days: int = FORECAST_DAYS
    ma_windows: List[int] = None

    def __post_init__(self):
        if self.ma_windows is None:
            self.ma_windows = MA_WINDOWS
