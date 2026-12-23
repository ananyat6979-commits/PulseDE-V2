"""The part of the page that the full and the lite dashboard share."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard import parts

SHOWN = 25


def mode() -> str:
    return "dark" if st.context.theme.type == "dark" else "light"


def headlines(df: pd.DataFrame, rollup: pd.DataFrame | None = None) -> None:
    """The listing first, then the charts that count it."""
    now = mode()
    st.html(parts.style(now))
    st.title(parts.summary(df))
    if df.empty:
        st.write("Nothing matches these filters. Widen them to see headlines.")
        return

    doubtful = parts.least_sure(df)
    if not doubtful.empty:
        st.header("Read these yourself")
        st.write(
            "The first model was run several times with parts of it switched off at random, "
            "and its combined answer on these headlines was the most mixed."
        )
        st.html(parts.key(now) + parts.listing(doubtful))

    if rollup is not None:
        st.header("Hour by hour")
        if rollup.empty:
            st.write("The hourly count fills in about an hour after the first headlines.")
        else:
            st.plotly_chart(parts.hourly_chart(rollup, now), width="stretch")

    st.header("Latest headlines")
    st.html(parts.key(now) + parts.listing(df.head(SHOWN)))
    if len(df) > SHOWN:
        st.caption(f"The newest {SHOWN} of {len(df):,}. The table below has them all.")
    with st.expander("The same headlines as a table"):
        st.dataframe(
            parts.table(df),
            width="stretch",
            hide_index=True,
            column_config={
                "Confidence": st.column_config.NumberColumn(format="percent"),
                "Uncertainty": st.column_config.NumberColumn(format="%.3f"),
            },
        )

    tickers = parts.ticker_counts(df)
    if not tickers.empty:
        st.header("Companies and tickers named")
        st.plotly_chart(parts.ticker_chart(tickers, now), width="stretch")

    if "ensemble_uncertainty" in df.columns:
        st.header("Confidence against uncertainty")
        st.write(
            "Each mark is a headline. Confidence comes from all three models together. "
            "Uncertainty comes from the repeated runs of the first model, so a headline can "
            "score high on both."
        )
        st.plotly_chart(parts.doubt_chart(df, now), width="stretch")
