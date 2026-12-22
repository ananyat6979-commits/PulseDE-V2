"""Kafka producer with snappy compression that reports what the broker confirmed.

Design: acks=all + enable.idempotence prevents duplicates from the client's own retries. An article
        can still be sent twice if marking it as seen fails, so storage removes duplicates.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from confluent_kafka import KafkaError, KafkaException, Producer
from prometheus_client import Counter, Histogram

from config.settings import settings
from src.ingestion.schema import RawArticle

logger = logging.getLogger(__name__)

PRODUCE_TOTAL = Counter(
    "pulsede_kafka_produce_total", "Kafka produce attempts", ["topic", "status"]
)
PRODUCE_LATENCY = Histogram(
    "pulsede_kafka_produce_latency_seconds",
    "Kafka produce latency",
    ["topic"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)


class ArticleProducer:
    """Thread-safe Kafka producer for RawArticle messages."""

    def __init__(self) -> None:
        conf: dict[str, Any] = {
            "bootstrap.servers": settings.kafka.bootstrap_servers,
            "acks": settings.kafka.acks,
            "retries": settings.kafka.retries,
            "linger.ms": settings.kafka.linger_ms,
            "batch.size": settings.kafka.batch_size,
            "compression.type": settings.kafka.compression_type,
            "enable.idempotence": "true",
            "delivery.timeout.ms": 30_000,
            "request.timeout.ms": 10_000,
            "socket.keepalive.enable": "true",
        }
        self._producer = Producer(conf)
        self._topic = settings.kafka.news_topic

    def publish_batch(self, articles: list[RawArticle]) -> list[RawArticle]:
        """Send the articles and return those the broker confirmed.

        The caller marks only these as seen, so anything else is fetched and sent again later."""
        delivered: list[RawArticle] = []
        for article in articles:
            self._publish_one(article, delivered)
        waiting = self._producer.flush(timeout=30)
        logger.info(
            "batch_published delivered=%d of %d waiting=%d topic=%s",
            len(delivered),
            len(articles),
            waiting,
            self._topic,
        )
        return delivered

    def _publish_one(self, article: RawArticle, delivered: list[RawArticle]) -> None:
        def on_delivery(err: KafkaError | None, _msg: Any) -> None:
            if err:
                logger.error("delivery_failed err=%s hash=%s", err, article.content_hash)
                PRODUCE_TOTAL.labels(topic=self._topic, status="error").inc()
            else:
                delivered.append(article)
                PRODUCE_TOTAL.labels(topic=self._topic, status="delivered").inc()

        payload = json.dumps(article.to_dict()).encode()
        with PRODUCE_LATENCY.labels(topic=self._topic).time():
            for attempt in range(5):
                try:
                    self._producer.produce(
                        topic=self._topic,
                        key=article.content_hash.encode(),
                        value=payload,
                        on_delivery=on_delivery,
                    )
                    break
                except BufferError:  # the local queue is full: let it drain, then try again
                    self._producer.poll(2**attempt)
                except KafkaException as exc:
                    logger.error("produce_error err=%s hash=%s", exc, article.content_hash)
                    PRODUCE_TOTAL.labels(topic=self._topic, status="error").inc()
                    break
            self._producer.poll(0)

    def close(self) -> None:
        self._producer.flush(timeout=30)

    def __enter__(self) -> ArticleProducer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
