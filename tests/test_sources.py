"""Source clients: transient failures are retried, persistent ones surface."""
import json

import pytest
import requests

from shef.sources import openmeteo


class Resp:
    def __init__(self, status, text="{}"):
        self.status_code = status
        self.text = text

    def json(self):
        return json.loads(self.text)


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(openmeteo.time, "sleep", lambda s: None)


def test_timeout_then_server_error_then_success(monkeypatch, no_sleep):
    outcomes = iter([requests.Timeout("handshake timed out"), Resp(503), Resp(200)])

    def fake_get(*a, **k):
        o = next(outcomes)
        if isinstance(o, Exception):
            raise o
        return o

    monkeypatch.setattr(openmeteo.requests, "get", fake_get)
    assert openmeteo._get("https://x", {}).status_code == 200


def test_persistent_network_failure_is_raised(monkeypatch, no_sleep):
    calls = []

    def fake_get(*a, **k):
        calls.append(1)
        raise requests.ConnectionError("down")

    monkeypatch.setattr(openmeteo.requests, "get", fake_get)
    with pytest.raises(requests.ConnectionError):
        openmeteo._get("https://x", {})
    assert len(calls) == openmeteo.RETRIES


def test_empty_200_is_retried(monkeypatch, no_sleep):
    # 2026-12-01: the archive API answered 200 with an empty body and the backfill crashed.
    outcomes = iter([Resp(200, ""), Resp(200, '{"hourly": {}}')])
    monkeypatch.setattr(openmeteo.requests, "get", lambda *a, **k: next(outcomes))
    assert openmeteo._get("https://x", {}).json() == {"hourly": {}}


def test_persistent_empty_200_is_raised(monkeypatch, no_sleep):
    calls = []
    monkeypatch.setattr(openmeteo.requests, "get", lambda *a, **k: calls.append(1) or Resp(200, ""))
    with pytest.raises(RuntimeError, match="without JSON"):
        openmeteo._get("https://x", {})
    assert len(calls) == openmeteo.RETRIES


def test_client_errors_are_not_retried(monkeypatch, no_sleep):
    calls = []
    monkeypatch.setattr(openmeteo.requests, "get", lambda *a, **k: calls.append(1) or Resp(400))
    assert openmeteo._get("https://x", {}).status_code == 400 and len(calls) == 1


def test_ercot_forecast_is_point_in_time():
    import pandas as pd
    from datetime import date

    from shef.sources import gridstatus
    from shef.timestamps import issue_time_utc

    day = date(2026, 10, 1)
    issue = issue_time_utc(day)                                  # 2026-09-30 15:00 UTC
    hours = pd.date_range("2026-10-01 05:00", periods=24, freq="h", tz="UTC")
    publishes = {issue - pd.Timedelta(minutes=90): 100.0,        # older
                 issue - pd.Timedelta(minutes=30): 200.0,        # latest legal: 09:30 CT
                 issue + pd.Timedelta(minutes=30): 999.0}        # after issue: must never be used

    class FakeGS:
        def get_dataset(self, **kw):
            assert kw["publish_time_end"] == issue
            return pd.DataFrame([{"interval_start_utc": h, "publish_time_utc": p, "south_central": v}
                                 for h in hours for p, v in publishes.items()])

    out = gridstatus.fetch_ercot_forecast(day, issue, FakeGS())
    assert len(out) == 24 and (out["forecast_mw"] == 200.0).all()
    assert (out["publish_time_utc"] <= issue).all()


def test_quota_guard_keeps_the_reserve():
    from shef.monitoring.benchmark import can_spend

    assert can_spend({"requests_used": 189, "requests_limit": 250}, reserve=60)
    assert not can_spend({"requests_used": 190, "requests_limit": 250}, reserve=60)


def test_gridstatus_requests_get_a_timeout(monkeypatch):
    # gridstatusio calls requests.get without one; a stalled connection hung the 2026-12-06 monitoring step.
    from gridstatusio import gs_client

    from shef.sources import gridstatus

    monkeypatch.setenv("GRIDSTATUS_API_KEY", "test")
    monkeypatch.setattr(gs_client, "requests", gs_client.requests)   # undo client()'s patch afterwards
    seen = {}
    monkeypatch.setattr(gridstatus.requests, "get", lambda *a, **k: seen.update(k) or Resp(200))
    gridstatus.client()
    gs_client.requests.get("https://x")
    assert seen["timeout"] == gridstatus.TIMEOUT
    gs_client.requests.get("https://x", timeout=5)
    assert seen["timeout"] == 5
    assert gs_client.requests.Timeout is requests.Timeout             # what its retry loop catches


def test_fetch_cities_is_one_request_split_back_by_city(monkeypatch):
    from datetime import date

    def loc(t):
        return {"hourly": {"time": ["2026-11-20T00:00"], "temperature_2m": [t]}}
    calls = []
    monkeypatch.setattr(openmeteo.requests, "get",
                        lambda url, params, timeout: calls.append(params) or Resp(200, json.dumps([loc(1.0), loc(2.0)])))
    df = openmeteo.fetch_cities("archive", ["austin", "san_antonio"], date(2026, 11, 20), date(2026, 11, 20))
    assert len(calls) == 1 and calls[0]["latitude"].count(",") == 1
    assert dict(zip(df["city"], df["temperature_2m"])) == {"austin": 1.0, "san_antonio": 2.0}
    with pytest.raises(RuntimeError, match="1 locations for 2 cities"):
        monkeypatch.setattr(openmeteo.requests, "get", lambda *a, **k: Resp(200, json.dumps(loc(1.0))))
        openmeteo.fetch_cities("archive", ["austin", "san_antonio"], date(2026, 11, 20), date(2026, 11, 20))


def test_retries_say_why(monkeypatch, no_sleep, capsys):
    outcomes = iter([Resp(429, "slow down"), Resp(200)])
    monkeypatch.setattr(openmeteo.requests, "get", lambda *a, **k: next(outcomes))
    openmeteo._get("https://archive-api.open-meteo.com/v1/archive", {})
    assert "archive-api.open-meteo.com: HTTP 429 'slow down'; retry 1 in 30 s" in capsys.readouterr().out
