"""Streamlit dashboard — real-time financial sentiment intelligence.

Features:
  WebSocket background thread → live article feed via Redis pub/sub
  One listing of headlines, each with its negative and positive share side by side
  The headlines marked unsure, listed first
  Plotly: positive and negative counts by hour and by ticker, confidence against uncertainty
  Sidebar: time window, confidence filter, sentiment filter, impact filter, ticker lookup
  30-second auto-refresh
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st
import websocket

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Streamlit runs this file as a script
from src.dashboard import page
from src.dashboard.parts import plural
from src.serving.auth import InsecureKeyError, create_access_token, signing_key

logger = logging.getLogger(__name__)

API_BASE = os.getenv("API_BASE", "http://localhost:8080/v1")
WS_URL = os.getenv("WS_URL", "ws://localhost:8080/ws/realtime")


def auth_header() -> dict[str, str]:
    """A fresh token each time, because tokens expire."""
    return {"Authorization": f"Bearer {create_access_token('dashboard')}"}


st.set_page_config(
    page_title="PulseDE",
    page_icon=":material/newspaper:",
    layout="wide",
    initial_sidebar_state="auto",
)


# ── WebSocket background listener ──────────────────────────────────────────────
@st.cache_resource
def live_feed() -> deque[dict[str, Any]]:
    """One listener per server, filling a queue that every page view reads."""
    queue: deque[dict[str, Any]] = deque(maxlen=200)

    def on_message(_ws: Any, message: str) -> None:
        queue.appendleft(json.loads(message))

    def on_error(_ws: Any, error: Exception) -> None:
        logger.warning("live_feed_error %s", error)

    def _run() -> None:
        while True:
            websocket.WebSocketApp(
                WS_URL, header=auth_header(), on_message=on_message, on_error=on_error
            ).run_forever(ping_interval=30, ping_timeout=10)
            time.sleep(5)

    threading.Thread(target=_run, daemon=True).start()
    return queue


# ── Data loaders (cached) ──────────────────────────────────────────────────────
@st.cache_data(ttl=30)
def load_recent(n: int = 300) -> pd.DataFrame:
    r = requests.get(
        f"{API_BASE}/sentiment/latest", params={"n": n}, headers=auth_header(), timeout=5
    )
    r.raise_for_status()
    return pd.DataFrame(r.json())


@st.cache_data(ttl=300)
def load_hourly(hours: int = 48) -> pd.DataFrame:
    r = requests.get(
        f"{API_BASE}/sentiment/hourly", params={"hours": hours}, headers=auth_header(), timeout=5
    )
    r.raise_for_status()
    return pd.DataFrame(r.json())


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("PulseDE")
    st.write("Financial headlines, read by three language models.")

    time_window = st.selectbox("Time window", ["1h", "6h", "24h", "48h", "7d"], index=2)
    hours = {"1h": 1, "6h": 6, "24h": 24, "48h": 48, "7d": 168}[time_window]

    min_confidence = st.slider("Lowest confidence", 0.0, 1.0, 0.5, 0.05)
    sentiment_filter = st.multiselect(
        "Reading",
        ["positive", "negative", "neutral"],
        default=["positive", "negative", "neutral"],
    )
    impact_filter = st.multiselect(
        "Market impact",
        ["high", "medium", "low", "unknown"],
        default=["high", "medium", "low", "unknown"],
    )
    show_uncertain = st.toggle("Include headlines marked unsure", value=True)
    auto_refresh = st.toggle("Refresh every 30 seconds", value=True)

    ticker_query = st.text_input("Look up a ticker", placeholder="AAPL")
    if ticker_query:
        try:
            r = requests.get(
                f"{API_BASE}/sentiment/ticker/{ticker_query.upper()}",
                headers=auth_header(),
                timeout=5,
            )
            if r.ok:
                t = r.json()
                st.write(
                    f"{plural(t['article_count'], 'headline')} for {t['ticker']}: "
                    f"{t['positive_pct']:.0%} positive, {t['negative_pct']:.0%} negative."
                )
            elif r.status_code == 404:
                st.info(f"No headlines for {ticker_query.upper()} in this window.")
            else:
                st.warning(f"The API answered {r.status_code}.")
        except (requests.RequestException, InsecureKeyError) as exc:
            st.warning(f"Ticker lookup failed: {exc}")

    st.caption(
        "Default weights: ProsusAI/finbert 50%, yiyanghkust/finbert-tone 30%, "
        "distilroberta-finetuned-financial-news 20%."
    )

# ── Service state ──────────────────────────────────────────────────────────────
try:
    health = requests.get(f"{API_BASE}/health", timeout=2).json()
    if health["status"] != "ok":
        st.warning("The API is running, but its database or its cache is not answering.")
except requests.RequestException:
    logger.warning("health_check_failed")

# ── Load + filter ──────────────────────────────────────────────────────────────
try:
    signing_key()
    df_raw = load_recent(n=500)
    df_hourly = load_hourly(hours=hours)
except InsecureKeyError as exc:
    st.error(str(exc))
    st.stop()
except requests.RequestException as exc:
    st.error(f"The API did not return data: {exc}")
    st.stop()

if df_raw.empty:
    st.warning("No headlines yet. Start the pipeline, then reload this page.")
    st.stop()

df = pd.concat([pd.DataFrame(list(live_feed())), df_raw], ignore_index=True)
df = df.drop_duplicates("article_hash") if "article_hash" in df.columns else df
df["published_at"] = pd.to_datetime(df["published_at"], utc=True, format="ISO8601")
df = df.sort_values("published_at", ascending=False)
df["ensemble_confidence"] = df["ensemble_confidence"].astype(float)

cutoff = datetime.now(UTC) - timedelta(hours=hours)
df = df[df["published_at"] >= cutoff]
df = df[df["ensemble_confidence"] >= min_confidence]
df = df[df["ensemble_sentiment"].isin(sentiment_filter)]
if "market_impact" in df.columns:
    df = df[df["market_impact"].isin(impact_filter)]
if not show_uncertain and "is_uncertain" in df.columns:
    df = df[~df["is_uncertain"].astype(bool)]

# ── Page ───────────────────────────────────────────────────────────────────────
page.headlines(df, df_hourly)

# ── Auto-refresh ───────────────────────────────────────────────────────────────
if auto_refresh:
    time.sleep(30)
    st.rerun()
