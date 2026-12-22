"""Nothing is lost between the sources, Kafka and the database, and nothing is stored twice."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.ingestion import kafka_producer, news_fetcher
from src.ingestion.schema import MarketImpact, RawArticle, Sentiment
from src.processing import kafka_consumer
from src.storage import timescale_writer


def _article(i: int) -> RawArticle:
    words = " ".join(f"w{(i * 7919 + k * 104729) % 99991}" for k in range(12))
    return RawArticle("test", words, f"http://example.org/{i}", datetime(2026, 1, 1, tzinfo=UTC))


class Msg:
    def __init__(self, offset: int, value: bytes, partition: int = 0) -> None:
        self._offset, self._value, self._partition = offset, value, partition

    def topic(self) -> str:
        return "news"

    def partition(self) -> int:
        return self._partition

    def offset(self) -> int:
        return self._offset

    def key(self) -> bytes:
        return b"k"

    def value(self) -> bytes:
        return self._value


def _msg(offset: int, partition: int = 0, **changes: Any) -> Msg:
    body = {**_article(offset).to_dict(), **changes}
    return Msg(offset, json.dumps(body).encode(), partition)


@pytest.fixture
def consumer(monkeypatch: pytest.MonkeyPatch) -> kafka_consumer.SentimentConsumer:
    monkeypatch.setattr(kafka_consumer, "Consumer", MagicMock())
    dlq = MagicMock()
    dlq.flush.return_value = 0
    monkeypatch.setattr(kafka_consumer, "Producer", MagicMock(return_value=dlq))
    monkeypatch.setattr(kafka_consumer.time, "sleep", MagicMock())
    monkeypatch.setattr(kafka_consumer.signal, "signal", MagicMock())
    output = {
        "sentiment": Sentiment.NEUTRAL,
        "confidence": 0.5,
        "uncertainty": 0.1,
        "positive_prob": 0.2,
        "negative_prob": 0.3,
        "neutral_prob": 0.5,
        "model_predictions": [],
        "is_uncertain": False,
    }
    features = SimpleNamespace(
        entities=[],
        tickers=[],
        sectors=[],
        is_forward_looking=False,
        has_negation=False,
        hedge_score=0.0,
        market_impact=MarketImpact.LOW,
    )
    ensemble, extractor = MagicMock(), MagicMock()
    ensemble.predict.side_effect = lambda texts: [output] * len(texts)
    extractor.extract_batch.side_effect = lambda texts: [features] * len(texts)
    return kafka_consumer.SentimentConsumer(ensemble, extractor, MagicMock(), MagicMock())


def _positions(call: Any) -> dict[int, int]:
    return {tp.partition: tp.offset for tp in call.kwargs["offsets"]}


def test_a_failed_write_reads_the_same_batch_again(
    consumer: kafka_consumer.SentimentConsumer,
) -> None:
    batch = [_msg(5), _msg(6), _msg(9, partition=1)]
    consumer._db.write_batch.side_effect = [OSError("database is down"), None]
    consumer._handle(batch)
    consumer._consumer.commit.assert_not_called()
    sought = {c.args[0].partition: c.args[0].offset for c in consumer._consumer.seek.call_args_list}
    assert sought == {0: 5, 1: 9}

    consumer._handle(batch)
    assert _positions(consumer._consumer.commit.call_args) == {0: 7, 1: 10}


@pytest.mark.parametrize(
    "bad",
    [
        Msg(6, b"not json"),
        Msg(6, b"\xff\xfe"),
        Msg(6, b"[1, 2]"),
        _msg(6, published_at="yesterday"),
        _msg(6, published_at=None),
        _msg(6, headline=None),
    ],
)
def test_a_malformed_message_goes_to_the_dead_letter_topic(
    consumer: kafka_consumer.SentimentConsumer, bad: Msg
) -> None:
    consumer._handle([_msg(5), bad, _msg(7)])
    assert consumer._dlq.produce.call_args.kwargs["value"] == bad.value()
    assert len(consumer._db.write_batch.call_args.args[0]) == 2
    assert _positions(consumer._consumer.commit.call_args) == {0: 8}


def test_a_message_is_not_dropped_when_the_dead_letter_topic_is_down(
    consumer: kafka_consumer.SentimentConsumer,
) -> None:
    consumer._dlq.flush.return_value = 1
    consumer._handle([Msg(6, b"not json")])
    consumer._consumer.commit.assert_not_called()
    consumer._consumer.seek.assert_called_once()


@pytest.fixture
def fetcher(monkeypatch: pytest.MonkeyPatch) -> news_fetcher.NewsFetcher:
    monkeypatch.setattr(news_fetcher.redis_lib, "Redis", MagicMock(side_effect=ConnectionError))
    f = news_fetcher.NewsFetcher()
    monkeypatch.setattr(f, "_fetch_newsapi", list)
    monkeypatch.setattr(f, "_fetch_rss_feeds", lambda: [_article(i) for i in range(180)])
    return f


def test_articles_over_the_maximum_arrive_on_the_next_fetch(
    fetcher: news_fetcher.NewsFetcher,
) -> None:
    first = fetcher.fetch_all()
    fetcher.mark_seen(first)
    second = fetcher.fetch_all()
    assert (len(first), len(second)) == (100, 80)
    assert len({a.content_hash for a in first + second}) == 180


def test_undelivered_articles_are_fetched_again(fetcher: news_fetcher.NewsFetcher) -> None:
    first = fetcher.fetch_all()
    assert [a.content_hash for a in fetcher.fetch_all()] == [a.content_hash for a in first]


def test_one_fetch_never_returns_the_same_article_twice(
    fetcher: news_fetcher.NewsFetcher, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fetcher, "_fetch_rss_feeds", lambda: [_article(1), _article(1)])
    assert len(fetcher.fetch_all()) == 1


def test_newsapi_stays_under_its_daily_limit(
    fetcher: news_fetcher.NewsFetcher, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr(news_fetcher.time, "monotonic", lambda: clock[0])
    fetches = 0
    for minute in range(0, 24 * 60, 5):
        clock[0] = minute * 60.0
        fetches += fetcher._newsapi_due()
    assert 0 < fetches * len(news_fetcher._NEWSAPI_QUERIES) <= 100


def test_the_producer_returns_only_confirmed_articles(monkeypatch: pytest.MonkeyPatch) -> None:
    callbacks: list[tuple[Callable[..., None], bytes]] = []

    class Broker:
        full = True

        def __init__(self, _conf: dict[str, Any]) -> None: ...

        def produce(self, *, key: bytes, on_delivery: Callable[..., None], **_: Any) -> None:
            if Broker.full:
                Broker.full = False
                raise BufferError
            callbacks.append((on_delivery, key))

        def poll(self, _timeout: float) -> int:
            return 0

        def flush(self, timeout: float) -> int:
            for i, (callback, _) in enumerate(callbacks):
                callback("broker error" if i == 1 else None, None)
            return 0

    monkeypatch.setattr(kafka_producer, "Producer", Broker)
    articles = [_article(i) for i in range(3)]
    delivered = kafka_producer.ArticleProducer().publish_batch(articles)
    assert delivered == [articles[0], articles[2]]
    assert len(callbacks) == 3


def test_the_insert_names_the_unique_key() -> None:
    assert "UNIQUE INDEX uq_sr_article" in timescale_writer._CREATE_UNIQUE
    assert "ON CONFLICT (article_hash, published_at)" in timescale_writer._INSERT
