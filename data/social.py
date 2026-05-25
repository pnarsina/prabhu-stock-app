"""
Social media sentiment: Reddit (PRAW) and X (Twitter API v2 via tweepy).
Scores use VADER compound in [-1, 1]. Graceful degradation when APIs are disabled or fail.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from config import (
    REDDIT_CLIENT_ID,
    REDDIT_CLIENT_SECRET,
    REDDIT_PASSWORD,
    REDDIT_USERNAME,
    REDDIT_USER_AGENT,
    SOCIAL_REDDIT_ENABLED,
    SOCIAL_REDDIT_MAX_POSTS,
    SOCIAL_REDDIT_SUBREDDITS,
    SOCIAL_REDDIT_TIME_FILTER,
    SOCIAL_TWITTER_ENABLED,
    SOCIAL_TWITTER_MAX_RESULTS,
    TWITTER_BEARER_TOKEN,
)


def _vader_scores(texts: List[str]) -> List[float]:
    if not texts:
        return []
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        return [0.0] * len(texts)
    analyzer = SentimentIntensityAnalyzer()
    out: List[float] = []
    for t in texts:
        if not t or not str(t).strip():
            out.append(0.0)
            continue
        compound = analyzer.polarity_scores(str(t)[:8000])["compound"]
        out.append(float(compound))
    return out


def _weight_for_reddit_post(score: int, num_comments: int) -> float:
    s = max(1.0, 1.0 + math.log1p(max(0, score)))
    c = max(1.0, 1.0 + math.log1p(max(0, num_comments)))
    return s * c


def _reddit_client():
    import praw

    kwargs = {
        "client_id": REDDIT_CLIENT_ID,
        "client_secret": REDDIT_CLIENT_SECRET,
        "user_agent": REDDIT_USER_AGENT,
    }
    if REDDIT_USERNAME and REDDIT_PASSWORD:
        kwargs["username"] = REDDIT_USERNAME
        kwargs["password"] = REDDIT_PASSWORD
    reddit = praw.Reddit(**kwargs)
    if not (REDDIT_USERNAME and REDDIT_PASSWORD):
        reddit.read_only = True
    return reddit


def _fetch_reddit_sentiment(
    ticker: str,
) -> Tuple[Optional[float], int, Optional[str], List[str], List[str]]:
    """
    Returns (mean_compound_score, post_count, short_summary, errors, text_samples).
    """
    errors: List[str] = []
    if not REDDIT_CLIENT_ID or not REDDIT_CLIENT_SECRET:
        return None, 0, None, ["Reddit credentials not configured (REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET)."], []

    sym = ticker.upper().strip()
    if not sym:
        return None, 0, None, ["Empty ticker."], []

    query = f'"{sym}" OR ${sym}'
    texts: List[str] = []
    weights: List[float] = []

    try:
        reddit = _reddit_client()
        sub = reddit.subreddit(SOCIAL_REDDIT_SUBREDDITS.replace(" ", ""))
        limit = max(1, min(SOCIAL_REDDIT_MAX_POSTS, 100))
        tf = SOCIAL_REDDIT_TIME_FILTER if SOCIAL_REDDIT_TIME_FILTER in (
            "hour", "day", "week", "month", "year", "all",
        ) else "week"

        for submission in sub.search(query, limit=limit, time_filter=tf, sort="new"):
            parts = [submission.title or ""]
            if submission.selftext:
                parts.append(submission.selftext[:2000])
            text = " ".join(parts).strip()
            if not text:
                continue
            texts.append(text)
            sc = int(getattr(submission, "score", 0) or 0)
            nc = int(getattr(submission, "num_comments", 0) or 0)
            weights.append(_weight_for_reddit_post(sc, nc))

    except Exception as e:
        errors.append(f"Reddit: {e}")
        return None, 0, None, errors, []

    if not texts:
        return (
            None,
            0,
            f"No Reddit posts matched {sym} in r/{SOCIAL_REDDIT_SUBREDDITS.replace('+', ', r/')} ({tf}).",
            errors,
            [],
        )

    compounds = _vader_scores(texts)
    if not weights or len(weights) != len(compounds):
        weights = [1.0] * len(compounds)

    wsum = sum(weights)
    if wsum <= 0:
        mean_score = sum(compounds) / len(compounds)
    else:
        mean_score = sum(c * w for c, w in zip(compounds, weights)) / wsum

    n = len(texts)
    summary = (
        f"Reddit: {n} posts (weighted VADER compound {mean_score:+.2f}) in "
        f"r/{SOCIAL_REDDIT_SUBREDDITS.replace('+', ', r/')} over last {tf}."
    )
    return round(mean_score, 4), n, summary, errors, texts[:40]


def _fetch_twitter_sentiment(
    ticker: str,
) -> Tuple[Optional[float], int, Optional[str], List[str], List[str]]:
    errors: List[str] = []
    if not TWITTER_BEARER_TOKEN:
        return None, 0, None, ["TWITTER_BEARER_TOKEN not set."], []

    sym = ticker.upper().strip()
    if not sym:
        return None, 0, None, ["Empty ticker."], []

    try:
        import tweepy
    except ImportError:
        return None, 0, None, ["tweepy not installed."], []

    query = f"${sym} OR {sym} lang:en -is:retweet"
    max_r = max(10, min(SOCIAL_TWITTER_MAX_RESULTS, 100))

    try:
        client = tweepy.Client(bearer_token=TWITTER_BEARER_TOKEN)
        resp = client.search_recent_tweets(
            query=query,
            max_results=max_r,
            tweet_fields=["text", "public_metrics"],
        )
    except Exception as e:
        errors.append(f"Twitter: {e}")
        return None, 0, None, errors, []

    if not resp.data:
        return None, 0, f"No recent tweets matched {sym}.", errors, []

    texts: List[str] = []
    weights: List[float] = []
    for tw in resp.data:
        t = (tw.text or "").strip()
        if not t:
            continue
        texts.append(t)
        pm = getattr(tw, "public_metrics", None)
        likes = retweets = 0
        if pm is not None:
            if isinstance(pm, dict):
                likes = int(pm.get("like_count") or 0)
                retweets = int(pm.get("retweet_count") or 0)
            else:
                likes = int(getattr(pm, "like_count", None) or 0)
                retweets = int(getattr(pm, "retweet_count", None) or 0)
        w = 1.0 + math.log1p(max(0, likes) + max(0, retweets))
        weights.append(w)

    if not texts:
        return None, 0, f"No tweet text for {sym}.", errors, []

    compounds = _vader_scores(texts)
    wsum = sum(weights)
    mean_score = sum(c * w for c, w in zip(compounds, weights)) / wsum if wsum > 0 else sum(compounds) / len(compounds)
    n = len(texts)
    summary = f"X: {n} tweets (weighted VADER compound {mean_score:+.2f}), recent search."
    return round(mean_score, 4), n, summary, errors, texts[:40]


def _sentiment_label(score: Optional[float]) -> str:
    if score is None:
        return "neutral"
    if score >= 0.15:
        return "bullish"
    if score <= -0.15:
        return "bearish"
    return "neutral"


def _combine_scores(
    reddit_score: Optional[float],
    reddit_n: int,
    twitter_score: Optional[float],
    twitter_n: int,
) -> Tuple[float, str]:
    """Combined score in [-1, 1] and label."""
    parts: List[Tuple[float, float]] = []
    if reddit_score is not None and reddit_n > 0:
        parts.append((reddit_score, max(1.0, math.log1p(reddit_n))))
    if twitter_score is not None and twitter_n > 0:
        parts.append((twitter_score, max(1.0, math.log1p(twitter_n))))
    if not parts:
        return 0.0, "neutral"
    wsum = sum(w for _, w in parts)
    combined = sum(s * w for s, w in parts) / wsum
    return round(combined, 4), _sentiment_label(combined)


def compute_social_sentiment(ticker: str) -> Dict[str, Any]:
    """
    Aggregate sentiment for ticker from Reddit and optionally X.
    Keys match app expectations; adds combined_score, reddit_post_count, twitter_post_count, errors.
    """
    all_errors: List[str] = []
    reddit_score: Optional[float] = None
    reddit_summary: Optional[str] = None
    reddit_n = 0
    twitter_score: Optional[float] = None
    twitter_summary: Optional[str] = None
    twitter_n = 0

    reddit_texts: List[str] = []
    twitter_texts: List[str] = []
    if SOCIAL_REDDIT_ENABLED:
        rs, rn, rsum, err, rtexts = _fetch_reddit_sentiment(ticker)
        reddit_score, reddit_n, reddit_summary = rs, rn, rsum
        reddit_texts = rtexts or []
        all_errors.extend(err)
    else:
        reddit_summary = "Reddit disabled (SOCIAL_REDDIT_ENABLED=false)."

    if SOCIAL_TWITTER_ENABLED:
        ts, tn, tsum, err, ttexts = _fetch_twitter_sentiment(ticker)
        twitter_score, twitter_n, twitter_summary = ts, tn, tsum
        twitter_texts = ttexts or []
        all_errors.extend(err)
    else:
        twitter_summary = "X/Twitter disabled (SOCIAL_TWITTER_ENABLED=false)."

    combined_score, combined_sentiment = _combine_scores(
        reddit_score, reddit_n, twitter_score, twitter_n,
    )

    lines = []
    if reddit_summary:
        lines.append(reddit_summary)
    if twitter_summary:
        lines.append(twitter_summary)
    if all_errors:
        lines.append("Issues: " + "; ".join(all_errors[:3]))

    if not any([reddit_n, twitter_n]) and not all_errors:
        summary = (
            "No social posts found for this ticker. Enable Reddit/X in .env and add API credentials."
        )
        source = "empty"
    elif not any([reddit_n, twitter_n]):
        summary = " ".join(lines) if lines else "Social sentiment unavailable."
        source = "partial"
    else:
        summary = " ".join(lines)
        source = "live"

    parts_tb: List[str] = []
    for t in (reddit_texts or [])[:12]:
        parts_tb.append(str(t)[:1500])
    for t in (twitter_texts or [])[:12]:
        parts_tb.append(str(t)[:1500])
    text_bundle = " ".join(parts_tb).strip()[:12000]

    return {
        "reddit_score": reddit_score,
        "reddit_summary": reddit_summary,
        "reddit_post_count": reddit_n,
        "twitter_score": twitter_score,
        "twitter_summary": twitter_summary,
        "twitter_post_count": twitter_n,
        "combined_sentiment": combined_sentiment,
        "combined_score": combined_score,
        "summary": summary,
        "source": source,
        "errors": all_errors,
        "text_bundle": text_bundle,
    }


def get_social_sentiment(ticker: str) -> Dict[str, Any]:
    """Public entry (uncached). App may wrap with Streamlit cache."""
    return compute_social_sentiment(ticker)
