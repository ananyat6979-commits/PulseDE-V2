"""Streamlit dashboard — lite mode, reads directly from SQLite.
No Redis, no FastAPI, no Kafka required.
"""

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Streamlit runs this file as a script
from src.dashboard import page

DB_PATH = "pulsede_lite.db"

st.set_page_config(page_title="PulseDE lite", page_icon=":material/newspaper:", layout="wide")


@st.cache_data(ttl=10)
def load_data() -> pd.DataFrame:
    try:
        con = sqlite3.connect(DB_PATH)
        df = pd.read_sql(
            "SELECT * FROM sentiment_results ORDER BY published_at DESC LIMIT 500", con
        )
        con.close()
        if "tickers" in df.columns:
            df["tickers"] = df["tickers"].apply(lambda x: json.loads(x) if x else [])
        return df
    except Exception:
        return pd.DataFrame()


df = load_data()

if df.empty:
    st.warning("No headlines yet. Run `python run_lite.py` first, then reload this page.")
    st.stop()

page.headlines(df)

st.caption("Lite mode: read from a local SQLite file, newest 500 headlines.")
if st.button("Reload the file"):
    st.cache_data.clear()
    st.rerun()
