"""The ticker lookup against a real TimescaleDB and Redis. Runs only on a database named *_test."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import text

from config.settings import settings
from src.ingestion.schema import MarketImpact, Sentiment, SentimentResult
from src.serving import api, auth
from src.storage.redis_cache import RedisCache
from src.storage.timescale_writer import TimescaleWriter

pytestmark = pytest.mark.skipif(
    not settings.db.name.endswith("_test"), reason="needs the test database"
)
TICKER = "ZZTEST"


def _result(name: str, sentiment: Sentiment, hours_ago: float = 1) -> SentimentResult:
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    return SentimentResult(
        article_hash=name,
        headline=name,
        url=f"http://example.org/{name}",
        source="test",
        published_at=now - timedelta(hours=hours_ago),
        processed_at=now,
        ensemble_sentiment=sentiment,
        ensemble_confidence=0.8,
        ensemble_uncertainty=0.2,
        positive_prob=0.8,
        negative_prob=0.1,
        neutral_prob=0.1,
        model_predictions=[],
        entities=[],
        tickers=[TICKER],
        sectors=[],
        is_forward_looking=False,
        has_negation=False,
        hedge_score=0.0,
        market_impact=MarketImpact.UNKNOWN,
        is_uncertain=False,
    )


def test_every_figure_covers_the_same_articles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: the percentages covered the newest batch and the count covered every batch."""
    db, cache = TimescaleWriter(), RedisCache()
    with db._engine.begin() as conn:
        conn.execute(text("DELETE FROM sentiment_results WHERE :t = ANY(tickers)"), {"t": TICKER})
    monkeypatch.setattr(settings.api, "secret_key", SecretStr("k" * 32))
    monkeypatch.setattr(api, "_db", db)
    monkeypatch.setattr(api, "_cache", cache)
    client = TestClient(api.app)
    headers = {"Authorization": f"Bearer {auth.create_access_token('ticker-test')}"}

    def store(*results: SentimentResult) -> None:
        db.write_batch(list(results))
        cache.cache_results(list(results))

    def ask(hours: int) -> tuple[int, float, float, str]:
        body = client.get(
            f"/v1/sentiment/ticker/{TICKER.lower()}", params={"hours": hours}, headers=headers
        ).json()
        return (body["article_count"], body["positive_pct"], body["negative_pct"], body["source"])

    store(_result("a", Sentiment.POSITIVE), _result("b", Sentiment.POSITIVE))
    assert ask(24) == (2, 1.0, 0.0, "db")
    assert ask(24) == (2, 1.0, 0.0, "cache")
    newest = _result("c", Sentiment.NEGATIVE)
    store(newest)
    assert ask(24) == (3, 0.6667, 0.3333, "db")
    store(newest)  # Kafka may deliver a message twice
    assert ask(24) == (3, 0.6667, 0.3333, "db")
    store(_result("old", Sentiment.NEGATIVE, hours_ago=30))
    assert ask(24)[:3] == (3, 0.6667, 0.3333)
    assert ask(48) == (4, 0.5, 0.5, "db")  # another period is another answer
    assert ask(48)[3] == "cache"
