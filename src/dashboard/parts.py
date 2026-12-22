"""The pieces both dashboards draw: the opening sentence, the listing and the charts."""

from __future__ import annotations

import ast
from html import escape
from typing import Any
from urllib.parse import urlsplit

import pandas as pd
import plotly.graph_objects as go

READINGS = ("positive", "negative", "neutral")
COLOURS = {
    "light": {"positive": "#1d4fa3", "negative": "#c23b12", "neutral": "#66756b"},
    "dark": {"positive": "#5b93e8", "negative": "#e06a3c", "neutral": "#93a599"},
}
SYMBOLS = {"positive": "triangle-up", "negative": "triangle-down", "neutral": "circle"}

_STYLE = """
<style>
.sheet { border-top: 2px solid; margin: 0; padding: 0; font-variant-numeric: tabular-nums; }
.sheet > div { display: grid; grid-template-columns: 6.2rem minmax(0, 1fr) 13rem 7.5rem;
  column-gap: 1rem; align-items: center; padding: .5rem .6rem; line-height: 1.35; }
.sheet > div:nth-child(even) { background: BAND; }
.sheet .when, .sheet .from { font-size: .85rem; opacity: .85; }
.sheet .said { font-weight: 600; overflow-wrap: anywhere; }
.sheet .said a { color: inherit; text-decoration: underline;
  text-decoration-color: color-mix(in srgb, currentColor 35%, transparent);
  text-underline-offset: .2em; }
.sheet .from { display: block; font-weight: 400; }
.sheet .bar { display: grid; grid-template-columns: 1fr 1fr; height: .8rem; }
.sheet .bar i { display: block; height: 100%; }
.sheet .bar span:first-child { border-right: 1px solid; }
.sheet .bar span:first-child i { background: NEGATIVE; margin-left: auto; }
.sheet .bar span:last-child i { background: POSITIVE; }
.sheet .read { font-size: .92rem; }
.sheet .unsure { display: block; font-weight: 750; }
.sheet .unsure::before { content: "? "; }
.key { font-size: .9rem; margin: 0 0 .5rem; }
.key b { display: inline-block; width: .8em; height: .8em; margin: 0 .35em 0 .1em; }
.key span { margin-right: 1.1em; white-space: nowrap; }
@media (max-width: 48rem) {
  .sheet > div { grid-template-columns: minmax(0, 1fr) 7.5rem; row-gap: .35rem; }
  .sheet .when { grid-column: 1 / -1; }
  .sheet .said { grid-column: 1 / -1; }
}
</style>
"""


def style(mode: str) -> str:
    colours = COLOURS[mode]
    band = "#e3f0e2" if mode == "light" else "#182b21"
    return (
        _STYLE.replace("BAND", band)
        .replace("NEGATIVE", colours["negative"])
        .replace("POSITIVE", colours["positive"])
    )


def as_list(value: Any) -> list[str]:
    """Tickers arrive as a list from the API and as text from a stored row."""
    if isinstance(value, str):
        value = ast.literal_eval(value) if value else []
    return [str(v) for v in value] if isinstance(value, list | tuple) else []


def plural(count: int, noun: str) -> str:
    return f"{count:,} {noun}" if count == 1 else f"{count:,} {noun}s"


def summary(df: pd.DataFrame) -> str:
    """What the headlines on the page add up to, in one sentence."""
    counts = df["ensemble_sentiment"].value_counts()
    parts = [f"{int(counts.get(r, 0)):,} {r}" for r in READINGS]
    text = f"{plural(len(df), 'headline')}: {parts[0]}, {parts[1]} and {parts[2]}."
    if "is_uncertain" in df.columns:
        unsure = int(df["is_uncertain"].astype(bool).sum())
        text += f" {unsure:,} marked unsure." if unsure else " None marked unsure."
    return text


def _headline(row: dict[str, Any]) -> str:
    text = escape(str(row.get("headline") or "No headline"))
    url = str(row.get("url") or "")
    if urlsplit(url).scheme in ("http", "https"):
        return f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener">{text}</a>'
    return text


def _line(row: dict[str, Any]) -> str:
    published = pd.to_datetime(row.get("published_at"), utc=True)
    when = "" if pd.isna(published) else f"{published:%d %b %H:%M}"
    source = [str(row.get("source") or "unknown source"), *as_list(row.get("tickers"))]
    positive = float(row.get("positive_prob") or 0.0)
    negative = float(row.get("negative_prob") or 0.0)
    reading = escape(str(row.get("ensemble_sentiment", "")))
    confidence = float(row.get("ensemble_confidence") or 0.0)
    unsure = '<span class="unsure">unsure</span>' if row.get("is_uncertain") else ""
    return (
        f'<div role="listitem"><span class="when">{when}</span>'
        f'<span class="said">{_headline(row)}'
        f'<span class="from">{escape(", ".join(source))}</span></span>'
        f'<span class="bar" role="img" aria-label="{positive:.0%} positive, '
        f'{negative:.0%} negative"><span><i style="width:{negative:.1%}"></i></span>'
        f'<span><i style="width:{positive:.1%}"></i></span></span>'
        f'<span class="read">{unsure}{reading} {confidence:.0%}</span></div>'
    )


def listing(df: pd.DataFrame) -> str:
    lines = "".join(_line({str(k): v for k, v in r.items()}) for r in df.to_dict("records"))
    return f'<div class="sheet" role="list">{lines}</div>'


def key(mode: str) -> str:
    colours = COLOURS[mode]
    return (
        f'<p class="key"><span><b style="background:{colours["negative"]}"></b>negative share, '
        f'to the left</span> <span><b style="background:{colours["positive"]}"></b>positive share, '
        "to the right</span> <span>Neutral is the space left over.</span></p>"
    )


def least_sure(df: pd.DataFrame, limit: int = 5) -> pd.DataFrame:
    """The marked headlines, most uncertain first."""
    if not {"is_uncertain", "ensemble_uncertainty"} <= set(df.columns):
        return df.head(0)
    marked = df[df["is_uncertain"].astype(bool)]
    return marked.sort_values("ensemble_uncertainty", ascending=False).head(limit)


def ticker_counts(df: pd.DataFrame, limit: int = 20) -> pd.DataFrame:
    """Headlines per ticker and reading, most mentioned first."""
    if "tickers" not in df.columns:
        return pd.DataFrame(columns=list(READINGS))
    rows = pd.DataFrame(
        {"ticker": df["tickers"].map(as_list), "reading": df["ensemble_sentiment"]}
    ).explode("ticker")
    rows = rows.dropna(subset=["ticker"])
    counts = rows.groupby(["ticker", "reading"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=list(READINGS), fill_value=0)
    return counts.loc[counts.sum(axis=1).sort_values(ascending=False, kind="stable").index[:limit]]


def _finish(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "title": None},
        bargap=0.25,
    )
    return fig


def _two_sided(counts: pd.DataFrame, mode: str, *, sideways: bool) -> go.Figure:
    """Positive counts on one side of zero and negative counts on the other."""
    fig = go.Figure()
    for reading, sign in (("negative", -1), ("positive", 1)):
        size = counts[reading] * sign
        fig.add_bar(
            x=size if sideways else counts.index,
            y=counts.index if sideways else size,
            orientation="h" if sideways else "v",
            name=reading,
            marker_color=COLOURS[mode][reading],
            customdata=counts[[reading, "neutral"]],
            hovertemplate=f"%{{customdata[0]}} {reading}, %{{customdata[1]}} neutral"
            "<extra>%{" + ("y" if sideways else "x") + "}</extra>",
        )
    reach = max(int(counts[["positive", "negative"]].to_numpy().max(initial=0)), 1)
    step = max(1, -(-reach // 4))
    ticks = list(range(-step * 4, step * 4 + 1, step))
    axis = {
        "tickvals": ticks,
        "ticktext": [str(abs(t)) for t in ticks],
        "range": [-reach * 1.08, reach * 1.08],
        "zeroline": True,
        "zerolinewidth": 1,
        "title": "Headlines",
    }
    fig.update_layout(barmode="relative", **{"xaxis" if sideways else "yaxis": axis})
    if sideways:
        fig.update_yaxes(autorange="reversed", type="category")
    return fig


def hourly_chart(rollup: pd.DataFrame, mode: str) -> go.Figure:
    hours = rollup.assign(bucket=pd.to_datetime(rollup["bucket"], utc=True))
    counts = hours.pivot_table(
        index="bucket",
        columns="ensemble_sentiment",
        values="article_count",
        aggfunc="sum",
        fill_value=0,
    ).reindex(columns=list(READINGS), fill_value=0)
    return _finish(_two_sided(counts, mode, sideways=False), 300)


def ticker_chart(counts: pd.DataFrame, mode: str) -> go.Figure:
    return _finish(_two_sided(counts, mode, sideways=True), 110 + 26 * len(counts))


def doubt_chart(df: pd.DataFrame, mode: str) -> go.Figure:
    """One mark per headline: the ensemble's confidence against the dropout uncertainty."""
    fig = go.Figure()
    for reading in READINGS:
        rows = df[df["ensemble_sentiment"] == reading]
        if rows.empty:
            continue
        fig.add_scatter(
            x=rows["ensemble_confidence"],
            y=rows["ensemble_uncertainty"],
            mode="markers",
            name=reading,
            text=rows["headline"].map(lambda h: escape(str(h))),
            marker={
                "color": COLOURS[mode][reading],
                "symbol": SYMBOLS[reading],
                "size": 10,
                "opacity": 0.8,
            },
            hovertemplate="%{text}<br>confidence %{x:.0%}, uncertainty %{y:.2f}<extra></extra>",
        )
    fig.update_xaxes(title="Confidence", tickformat=".0%")
    fig.update_yaxes(title="Uncertainty", rangemode="tozero")
    return _finish(fig, 340)


TABLE_COLUMNS = {
    "published_at": "Published",
    "headline": "Headline",
    "source": "Source",
    "ensemble_sentiment": "Reading",
    "ensemble_confidence": "Confidence",
    "ensemble_uncertainty": "Uncertainty",
    "market_impact": "Market impact",
    "tickers": "Tickers",
    "is_uncertain": "Unsure",
}


def table(df: pd.DataFrame) -> pd.DataFrame:
    """The same rows with plain column names, for sorting and download."""
    present = [c for c in TABLE_COLUMNS if c in df.columns]
    out = df[present].copy()
    if "is_uncertain" in present:
        out["is_uncertain"] = out["is_uncertain"].astype(bool)
    return out.rename(columns=TABLE_COLUMNS)
