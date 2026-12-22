"""The dashboards' shared pieces, and the lite page run against a real SQLite file."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.dashboard import parts

ROOT = Path(__file__).resolve().parents[2]


def row(headline: str = "Shares rise", **changes: Any) -> dict[str, Any]:
    return {
        "article_hash": headline,
        "published_at": "2026-01-05T09:30:00+00:00",
        "headline": headline,
        "url": "https://example.com/a",
        "source": "wire",
        "ensemble_sentiment": "positive",
        "ensemble_confidence": 0.8,
        "ensemble_uncertainty": 0.2,
        "positive_prob": 0.8,
        "negative_prob": 0.15,
        "neutral_prob": 0.05,
        "market_impact": "low",
        "tickers": ["ABC"],
        "is_uncertain": False,
        **changes,
    }


def test_the_summary_counts_every_reading() -> None:
    df = pd.DataFrame([row("a"), row("b", ensemble_sentiment="negative", is_uncertain=1), row("c")])
    assert parts.summary(df) == (
        "3 headlines: 2 positive, 1 negative and 0 neutral. 1 marked unsure."
    )
    assert parts.summary(df.head(0)).startswith("0 headlines")


def test_a_headline_cannot_add_markup() -> None:
    html = parts.listing(pd.DataFrame([row("<script>x</script>", source='"><b>')]))
    assert "<script>" not in html
    assert "<b>" not in html
    assert "&lt;script&gt;" in html


@pytest.mark.parametrize("url", ["javascript:alert(1)", "", "data:text/html,x"])
def test_only_web_addresses_become_links(url: str) -> None:
    assert "<a " not in parts.listing(pd.DataFrame([row(url=url)]))


def test_the_bar_shows_the_two_shares() -> None:
    html = parts.listing(pd.DataFrame([row()]))
    assert 'aria-label="80% positive, 15% negative"' in html
    assert "width:15.0%" in html
    assert "width:80.0%" in html


def test_least_sure_keeps_marked_rows_most_uncertain_first() -> None:
    df = pd.DataFrame(
        [
            row("low", is_uncertain=1, ensemble_uncertainty=0.6),
            row("not marked", ensemble_uncertainty=0.9),
            row("high", is_uncertain=1, ensemble_uncertainty=0.8),
        ]
    )
    assert parts.least_sure(df)["headline"].tolist() == ["high", "low"]


def test_ticker_counts_reads_lists_and_stored_text() -> None:
    df = pd.DataFrame(
        [
            row(tickers=["ABC", "XYZ"]),
            row(tickers="['XYZ']", ensemble_sentiment="negative"),
            row(tickers=[]),
        ]
    )
    counts = parts.ticker_counts(df)
    assert counts.index.tolist() == ["XYZ", "ABC"]
    assert counts.loc["XYZ", ["positive", "negative", "neutral"]].tolist() == [1, 1, 0]
    assert parts.ticker_counts(pd.DataFrame([row(tickers=[])])).empty


def test_the_hourly_chart_puts_negative_below_zero() -> None:
    bucket = "2026-01-05T09:00:00+00:00"
    rollup = pd.DataFrame(
        [
            {"bucket": bucket, "ensemble_sentiment": "negative", "article_count": 3},
            {"bucket": bucket, "ensemble_sentiment": "positive", "article_count": 2},
        ]
    )
    bars = {bar.name: list(bar.y) for bar in parts.hourly_chart(rollup, "light").data}
    assert bars == {"negative": [-3], "positive": [2]}


def test_the_lite_page_lists_what_the_file_holds(tmp_path: Path) -> None:
    rows = [row("Profit warning at ABC", is_uncertain=1), row("Rates held")]
    con = sqlite3.connect(tmp_path / "pulsede_lite.db")
    pd.DataFrame([{**r, "tickers": json.dumps(r["tickers"])} for r in rows]).to_sql(
        "sentiment_results", con, index=False
    )
    con.close()
    code = (
        "import sys; from streamlit.testing.v1 import AppTest;"
        "t = AppTest.from_file(sys.argv[1], default_timeout=30).run();"
        "assert not t.exception, t.exception;"
        "assert t.title[0].value.startswith('2 headlines'), t.title[0].value;"
        "assert t.header[0].value == 'Read these yourself'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(ROOT / "src/dashboard/streamlit_lite.py")],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-1500:]
