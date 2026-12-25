"""run_offline.get_state: a dropped keep-alive connection is retried, a persistent failure still raises."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

import run_offline  # noqa: E402


def client_failing(times: int) -> tuple[httpx.Client, list[int]]:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) <= times:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.", request=request)
        return httpx.Response(200, json={"sources": [], "cameras": []})

    return httpx.Client(base_url="http://api.test/api", transport=httpx.MockTransport(handler)), calls


def test_get_state_retries_a_dropped_connection(monkeypatch):
    monkeypatch.setattr(run_offline.time, "sleep", lambda _s: None)
    client, calls = client_failing(1)
    assert run_offline.get_state(client) == {"sources": [], "cameras": []}
    assert len(calls) == 2


def test_get_state_gives_up_after_three_attempts(monkeypatch):
    monkeypatch.setattr(run_offline.time, "sleep", lambda _s: None)
    client, calls = client_failing(3)
    with pytest.raises(httpx.RemoteProtocolError):
        run_offline.get_state(client)
    assert len(calls) == 3
