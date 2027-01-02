"""Only holders of a token signed with a private key reach the API or its live stream."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from jose import jwt
from pydantic import SecretStr
from starlette.websockets import WebSocketDisconnect

from config.settings import settings
from src.serving import api, auth
from src.storage.redis_cache import RedisCache

KEY = "k" * 32
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def private_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings.api, "secret_key", SecretStr(KEY))


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    cache = MagicMock()
    cache.is_rate_limited.return_value = False
    cache.get_latest.return_value = [{"headline": "x"}]
    messages: list[Any] = [{"data": "first"}, None, {"data": "second"}]
    cache.get_pubsub.return_value.get_message.side_effect = lambda **_: (
        messages.pop(0) if messages else time.sleep(0.01)
    )
    monkeypatch.setattr(api, "_cache", cache)
    monkeypatch.setattr(api, "_db", MagicMock())
    return TestClient(api.app)


@pytest.mark.parametrize("key", ["", "short", "change-me-in-production-use-openssl-rand-hex-32"])
def test_an_unsafe_signing_key_is_refused(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setattr(settings.api, "secret_key", SecretStr(key))
    with pytest.raises(auth.InsecureKeyError):
        auth.create_access_token("someone")


@pytest.mark.parametrize(
    "header",
    [
        None,
        "dev-token",
        "Bearer dev-token",
        "Bearer " + jwt.encode({"sub": "x"}, "change-me-in-production"),
        "Bearer " + jwt.encode({"sub": "x", "exp": 1}, KEY),
        "Bearer " + jwt.encode({"name": "x"}, KEY),
    ],
)
def test_requests_without_a_valid_token_are_refused(client: TestClient, header: str | None) -> None:
    headers = {"Authorization": header} if header else {}
    assert client.get("/v1/sentiment/latest", headers=headers).status_code == 401
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/ws/realtime", headers=headers),
    ):
        pass


def test_a_valid_token_reads_data_and_the_live_stream(client: TestClient) -> None:
    headers = {"Authorization": f"Bearer {auth.create_access_token('someone')}"}
    assert client.get("/v1/sentiment/latest", headers=headers).json() == [{"headline": "x"}]
    with client.websocket_connect("/ws/realtime", headers=headers) as ws:
        assert [ws.receive_text(), ws.receive_text()] == ["first", "second"]


def test_the_rate_limit_window_is_not_extended_by_new_requests() -> None:
    cache = RedisCache.__new__(RedisCache)
    pipe = MagicMock()
    pipe.execute.return_value = [None, 61]
    cache._r = MagicMock()
    cache._r.pipeline.return_value = pipe
    assert cache.is_rate_limited("someone", limit=60)
    assert pipe.set.call_args.kwargs == {"ex": 60, "nx": True}
    pipe.expire.assert_not_called()


def test_the_dashboard_starts_as_a_script() -> None:
    code = (
        "from streamlit.testing.v1 import AppTest;"
        "t = AppTest.from_file('src/dashboard/streamlit_app.py', default_timeout=30).run();"
        "assert not t.exception, t.exception;"
        "assert 'API did not return data' in t.error[0].value"
    )
    env = {**os.environ, "API_SECRET_KEY": KEY, "API_BASE": "http://127.0.0.1:9/v1"}
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr[-1500:]


def test_an_unknown_ticker_is_not_cached(client: TestClient) -> None:
    cache, db = api._cache, api._db
    assert isinstance(cache, MagicMock)
    assert isinstance(db, MagicMock)
    cache.get_ticker_summary.return_value = None
    db.query_ticker_summary.return_value = None
    headers = {"Authorization": f"Bearer {auth.create_access_token('someone')}"}
    assert client.get("/v1/sentiment/ticker/none", headers=headers).status_code == 404
    db.query_ticker_summary.assert_called_once_with("NONE", hours=24)
    cache.cache_ticker_summary.assert_not_called()
