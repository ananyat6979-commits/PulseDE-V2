"""Redis caching layer.

Responsibilities:
  Cache latest N results as a sorted set scored by published_at timestamp
  Per-ticker summaries from the database, kept until a new article arrives or for 5 minutes
  Pub/Sub channel for WebSocket real-time push
  Fixed-window rate limiter for the FastAPI layer: one count per client, reset every window,
  so up to twice the limit can pass in a short time across a reset
"""

from __future__ import annotations

import json
import logging
from typing import Any

import redis as redis_lib

from config.settings import settings
from src.ingestion.schema import SentimentResult

logger = logging.getLogger(__name__)

_LATEST_KEY = "pulsede:latest"
_TICKER_KEY_TPL = "pulsede:ticker:{ticker}"
_TICKER_TTL_S = 300
_RATE_KEY_TPL = "pulsede:rate:{client_id}"
_PUBSUB_CHANNEL = "pulsede:realtime"


class RedisCache:
    def __init__(self) -> None:
        self._r = redis_lib.Redis(
            host=settings.redis.host,
            port=settings.redis.port,
            db=settings.redis.db,
            password=(
                settings.redis.password.get_secret_value() if settings.redis.password else None
            ),
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
            retry_on_timeout=True,
        )

    def cache_results(self, results: list[SentimentResult]) -> None:
        pipe = self._r.pipeline()
        ttl = settings.redis.ttl_seconds
        for r in results:
            value = json.dumps(r.to_dict())
            pipe.zadd(_LATEST_KEY, {value: r.published_at.timestamp()})
            pipe.publish(_PUBSUB_CHANNEL, value)
        pipe.zremrangebyrank(_LATEST_KEY, 0, -1001)  # keep latest 1000
        pipe.expire(_LATEST_KEY, ttl)
        pipe.execute()
        self._forget_ticker_summaries(results)

    def get_latest(self, n: int = 100) -> list[dict[str, Any]]:
        raw = self._r.zrevrange(_LATEST_KEY, 0, n - 1)
        return [json.loads(str(v)) for v in raw]

    def get_ticker_summary(self, ticker: str, hours: int) -> dict[str, Any] | None:
        raw = self._r.hget(_TICKER_KEY_TPL.format(ticker=ticker), str(hours))
        return json.loads(str(raw)) if raw else None

    def cache_ticker_summary(self, ticker: str, hours: int, summary: dict[str, Any]) -> None:
        """Keep an answer that the database gave. A new article for the ticker drops it."""
        key = _TICKER_KEY_TPL.format(ticker=ticker)
        pipe = self._r.pipeline()
        pipe.hset(key, str(hours), json.dumps(summary))
        pipe.expire(key, _TICKER_TTL_S)
        pipe.execute()

    def _forget_ticker_summaries(self, results: list[SentimentResult]) -> None:
        keys = {_TICKER_KEY_TPL.format(ticker=t) for r in results for t in r.tickers}
        if keys:
            self._r.delete(*keys)

    def is_rate_limited(self, client_id: str, limit: int = 60, window_s: int = 60) -> bool:
        key = _RATE_KEY_TPL.format(client_id=client_id)
        pipe = self._r.pipeline()
        pipe.set(key, 0, ex=window_s, nx=True)  # the window starts once and is not extended
        pipe.incr(key)
        _, count = pipe.execute()
        return int(count) > limit

    def get_pubsub(self) -> redis_lib.client.PubSub:
        ps = self._r.pubsub()
        ps.subscribe(_PUBSUB_CHANNEL)
        return ps

    def close(self) -> None:
        self._r.close()
