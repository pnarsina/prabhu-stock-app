"""
FinGPT / finance-LLM sentiment head.

- If ``artifacts/fingpt/fingpt_params.json`` exists with ``daily_drift`` / ``p_reaching_base``, uses it.
- Else if ``FIN_GPT_MODEL`` is set, ``transformers`` is installed, and ``text_bundle`` is non-empty,
  runs a sentiment-analysis pipeline (falls back to FinBERT on failure).
- Else maps **social combined_score** + optional keyword tilt on ``text_bundle``.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

_FINBERT_FALLBACK = "ProsusAI/finbert"


def _artifact_path() -> Path:
    return Path(__file__).resolve().parent.parent / "artifacts" / "fingpt" / "fingpt_params.json"


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _load_artifact() -> Optional[Dict[str, Any]]:
    p = _artifact_path()
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _sentiment_from_keywords(text: str) -> float:
    if not text or not str(text).strip():
        return 0.0
    t = str(text).lower()
    bull = len(re.findall(r"\b(bull|moon|calls|gamma|squeeze|beat|upgrade)\b", t))
    bear = len(re.findall(r"\b(bear|puts|crash|downgrade|miss|sec|lawsuit)\b", t))
    if bull + bear == 0:
        return 0.0
    return _clamp((bull - bear) / max(3, bull + bear), -1.0, 1.0)


def _pipeline_score(text: str, model_name: str) -> Optional[float]:
    try:
        from transformers import pipeline
    except ImportError:
        return None
    if not text.strip():
        return None
    chunk = text.strip()[:2000]
    try:
        clf = pipeline(
            "sentiment-analysis",
            model=model_name,
            truncation=True,
            max_length=512,
        )
        out = clf(chunk)
    except Exception:
        return None
    if not out:
        return None
    item = out[0]
    label = str(item.get("label", "")).lower()
    score = float(item.get("score", 0.5))
    if "pos" in label or label in ("label_1", "positive"):
        return _clamp(0.15 + (score - 0.5) * 1.2, -1.0, 1.0)
    if "neg" in label or label in ("label_0", "negative"):
        return _clamp(-0.15 - (score - 0.5) * 1.2, -1.0, 1.0)
    return _clamp((score - 0.5) * 1.5, -1.0, 1.0)


def predict_fingpt(
    text_bundle: Optional[str],
    social_sentiment: Dict[str, Any],
    forecast_days: int = 10,
    last_close: float = 0.0,
) -> Dict[str, Any]:
    lc = float(last_close) if last_close and last_close > 0 else 0.0
    text = (text_bundle or "").strip()
    social = social_sentiment or {}
    art = _load_artifact()
    model_env = (os.environ.get("FIN_GPT_MODEL") or "").strip()

    daily_drift: float
    p_base: float
    source_tag: str

    if art and isinstance(art, dict) and art.get("daily_drift") is not None:
        daily_drift = float(art["daily_drift"])
        p_base = float(art.get("p_reaching_base", art.get("p_base", 0.5)))
        source_tag = "model_fingpt_artifact"
    else:
        s_fin: Optional[float] = None
        if model_env and text:
            s_fin = _pipeline_score(text, model_env)
            if s_fin is None:
                s_fin = _pipeline_score(text, _FINBERT_FALLBACK)

        s_social = social.get("combined_score")
        try:
            s_social_f = float(s_social) if s_social is not None else 0.0
        except (TypeError, ValueError):
            s_social_f = 0.0
        s_social_f = _clamp(s_social_f, -1.0, 1.0)
        s_key = _sentiment_from_keywords(text)

        if s_fin is not None:
            source_tag = "model_fingpt_hf"
            s_blend = _clamp(0.55 * s_fin + 0.25 * s_social_f + 0.2 * s_key, -1.0, 1.0)
        else:
            source_tag = "model_fingpt_fallback"
            s_blend = _clamp(0.65 * s_social_f + 0.35 * s_key, -1.0, 1.0)

        daily_drift = _clamp(s_blend * 0.0024, -0.0028, 0.0028)
        p_base = _clamp(0.5 + s_blend * 0.22, 0.3, 0.7)

    daily_drift = _clamp(daily_drift, -0.025, 0.025)
    p_base = _clamp(p_base, 0.28, 0.72)

    daily_forecast: List[Dict[str, Any]] = []
    for d in range(1, forecast_days + 1):
        if lc > 0:
            pred_price = lc * ((1.0 + daily_drift) ** d)
        else:
            pred_price = 0.0
        if pred_price >= lc and lc > 0:
            p_reach = min(0.9, p_base + 0.04)
        else:
            p_reach = max(0.1, p_base - 0.04) if lc > 0 else 0.5
        daily_forecast.append({
            "day": d,
            "predicted_price": round(float(pred_price), 4),
            "p_reaching": round(float(p_reach), 4),
        })

    notes = {
        "model_fingpt_artifact": "FinGPT head: fingpt_params.json artifact.",
        "model_fingpt_hf": f"FinGPT/finance head: HF sentiment ({model_env or _FINBERT_FALLBACK}).",
        "model_fingpt_fallback": "FinGPT head: social + keyword fallback (set FIN_GPT_MODEL + pip install transformers torch for HF).",
    }

    return {
        "daily_forecast": daily_forecast,
        "source": source_tag,
        "daily_drift": round(daily_drift, 6),
        "p_reaching_base": round(p_base, 4),
        "note": notes.get(source_tag, "FinGPT head."),
    }
