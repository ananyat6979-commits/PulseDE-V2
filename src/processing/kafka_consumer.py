"""Kafka consumer — orchestrates the full ML pipeline per batch.

Guarantees: at-least-once (offsets committed only after successful DB write). A failed batch is
            read again after a pause, never skipped. A message that cannot be parsed goes to the
            dead letter topic, so it cannot stop the consumer.
Batching:   polls up to batch_size=16 messages before running inference.
            This amortises model forward-pass overhead across a full batch.
Shutdown:   SIGTERM/SIGINT → graceful drain → close consumer.
Metrics:    Prometheus counters + E2E latency histogram.
"""

from __future__ import annotations

import json
import logging
import signal
import time
from datetime import UTC, datetime
from typing import Any

from confluent_kafka import Consumer, KafkaError, Message, Producer, TopicPartition
from prometheus_client import Counter, Histogram
from redis.exceptions import RedisError

from config.settings import settings
from src.ingestion.schema import RawArticle, SentimentResult
from src.ml.ensemble import SentimentEnsemble
from src.ml.feature_engineering import FinancialFeatureExtractor
from src.storage.redis_cache import RedisCache
from src.storage.timescale_writer import TimescaleWriter

logger = logging.getLogger(__name__)

CONSUMED = Counter("pulsede_consumer_messages_total", "Messages consumed", ["status"])
PROCESSED = Counter("pulsede_processed_articles_total", "Articles successfully processed")
E2E_LATENCY = Histogram(
    "pulsede_e2e_latency_seconds",
    "End-to-end latency kafka→DB",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0],
)


_MAX_BACKOFF_S = 60.0


class SentimentConsumer:
    """Stateful consumer — models loaded once, reused across all batches."""

    def __init__(
        self,
        ensemble: SentimentEnsemble,
        feature_extractor: FinancialFeatureExtractor,
        db_writer: TimescaleWriter,
        cache: RedisCache,
        batch_size: int = 16,
        poll_timeout_s: float = 1.0,
    ) -> None:
        self._ensemble = ensemble
        self._features = feature_extractor
        self._db = db_writer
        self._cache = cache
        self._batch_size = batch_size
        self._poll_timeout = poll_timeout_s
        self._running = False
        self._failures = 0
        self._dlq = Producer({"bootstrap.servers": settings.kafka.bootstrap_servers, "acks": "all"})

        conf: dict[str, Any] = {
            "bootstrap.servers": settings.kafka.bootstrap_servers,
            "group.id": settings.kafka.consumer_group,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,  # manual commit for at-least-once
            "max.poll.interval.ms": 300_000,
            "session.timeout.ms": 30_000,
        }
        self._consumer = Consumer(conf)
        self._consumer.subscribe([settings.kafka.news_topic])
        signal.signal(signal.SIGTERM, lambda *_: self.stop())
        signal.signal(signal.SIGINT, lambda *_: self.stop())

    def run(self) -> None:
        self._running = True
        logger.info("consumer_started topic=%s", settings.kafka.news_topic)
        try:
            while self._running:
                messages = self._poll_messages()
                if messages:
                    self._handle(messages)
        finally:
            self._consumer.close()
            logger.info("consumer_stopped")

    def stop(self) -> None:
        self._running = False

    def _poll_messages(self) -> list[Message]:
        batch: list[Message] = []
        deadline = time.monotonic() + self._poll_timeout
        while len(batch) < self._batch_size and time.monotonic() < deadline:
            msg = self._consumer.poll(timeout=0.05)
            if msg is None:
                continue
            error = msg.error()
            if error:
                if error.code() != KafkaError._PARTITION_EOF:
                    logger.error("kafka_error %s", error)
                    CONSUMED.labels(status="error").inc()
                continue
            batch.append(msg)
        return batch

    def _handle(self, messages: list[Message]) -> None:
        articles: list[RawArticle] = []
        try:
            for msg in messages:
                try:
                    articles.append(self._deserialise(json.loads(msg.value() or b"")))
                    CONSUMED.labels(status="ok").inc()
                except (KeyError, TypeError, ValueError) as exc:
                    self._send_to_dlq(msg, exc)
            if articles:
                self._process_batch(articles)
        except Exception as exc:
            self._failures += 1
            pause = min(2.0**self._failures, _MAX_BACKOFF_S)
            logger.error("batch_failed %s: reading it again in %.0fs", exc, pause)
            self._rewind(messages)
            time.sleep(pause)
            return
        self._failures = 0
        self._consumer.commit(offsets=self._next_offsets(messages), asynchronous=False)

    def _rewind(self, messages: list[Message]) -> None:
        """Go back to the first message of the batch on every partition it came from."""
        first: dict[tuple[str, int], int] = {}
        for topic, partition, offset in map(self._position, messages):
            first[topic, partition] = min(first.get((topic, partition), offset), offset)
        for (topic, partition), offset in first.items():
            self._consumer.seek(TopicPartition(topic, partition, offset))

    @staticmethod
    def _position(msg: Message) -> tuple[str, int, int]:
        topic, partition, offset = msg.topic(), msg.partition(), msg.offset()
        if topic is None or partition is None or offset is None:
            raise RuntimeError("Kafka returned a message without a position")
        return topic, partition, offset

    def _next_offsets(self, messages: list[Message]) -> list[TopicPartition]:
        last: dict[tuple[str, int], int] = {}
        for topic, partition, offset in map(self._position, messages):
            last[topic, partition] = max(last.get((topic, partition), -1), offset)
        return [TopicPartition(topic, part, offset + 1) for (topic, part), offset in last.items()]

    def _send_to_dlq(self, msg: Message, reason: Exception) -> None:
        """Store the raw message with the reason. Raises unless the broker confirms it."""
        errors: list[KafkaError] = []
        self._dlq.produce(
            topic=settings.kafka.dead_letter_topic,
            key=msg.key(),
            value=msg.value(),
            headers={"reason": f"{type(reason).__name__}: {reason}"[:500]},
            on_delivery=lambda err, _msg: errors.append(err) if err else None,
        )
        if self._dlq.flush(10) or errors:
            raise RuntimeError(f"dead letter delivery failed: {errors or 'timed out'}")
        logger.warning("dead_letter offset=%d reason=%s", msg.offset(), reason)
        CONSUMED.labels(status="dead_letter").inc()

    def _process_batch(self, articles: list[RawArticle]) -> None:
        texts = [(a.headline, a.body) for a in articles]
        headlines = [a.headline for a in articles]

        t0 = time.perf_counter()
        feature_vectors = self._features.extract_batch(texts)
        ensemble_outputs = self._ensemble.predict(headlines)
        elapsed = time.perf_counter() - t0
        E2E_LATENCY.observe(elapsed)

        results: list[SentimentResult] = []
        for article, fv, eo in zip(articles, feature_vectors, ensemble_outputs):
            results.append(
                SentimentResult(
                    article_hash=article.content_hash,
                    headline=article.headline,
                    url=article.url,
                    source=article.source,
                    published_at=article.published_at,
                    processed_at=datetime.now(UTC),
                    ensemble_sentiment=eo["sentiment"],
                    ensemble_confidence=eo["confidence"],
                    ensemble_uncertainty=eo["uncertainty"],
                    positive_prob=eo["positive_prob"],
                    negative_prob=eo["negative_prob"],
                    neutral_prob=eo["neutral_prob"],
                    model_predictions=eo["model_predictions"],
                    entities=fv.entities,
                    tickers=fv.tickers,
                    sectors=fv.sectors,
                    is_forward_looking=fv.is_forward_looking,
                    has_negation=fv.has_negation,
                    hedge_score=fv.hedge_score,
                    market_impact=fv.market_impact,
                    is_uncertain=eo["is_uncertain"],
                )
            )

        self._db.write_batch(results)
        PROCESSED.inc(len(results))
        try:
            self._cache.cache_results(results)
        except RedisError as exc:  # the rows are stored; the cache fills again with the next batch
            logger.warning("cache_write_failed %s", exc)

        logger.info(
            "batch_done count=%d elapsed=%.2fs arts/s=%.1f",
            len(results),
            elapsed,
            len(results) / elapsed,
        )

    @staticmethod
    def _deserialise(p: dict[str, Any]) -> RawArticle:
        for name in ("source", "headline", "url"):
            if not isinstance(p[name], str):
                raise TypeError(f"{name} must be text")
        return RawArticle(
            source=p["source"],
            headline=p["headline"],
            url=p["url"],
            published_at=datetime.fromisoformat(p["published_at"]),
            body=p.get("body", ""),
            author=p.get("author", ""),
        )
