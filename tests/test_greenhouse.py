import asyncio

import httpx2
import pytest

from src import jobs
from src.jobs import GREENHOUSE_MAX_ATTEMPTS, GreenhouseError, fetch_greenhouse_jobs


def fetch(token="gitlab", log=None):
    return asyncio.run(fetch_greenhouse_jobs(token, log))


def test_success_returns_jobs_and_requests_content(mock_http, no_sleep):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx2.Response(200, json={"jobs": [{"id": 1}, {"id": 2}]})

    mock_http(jobs, handler)
    assert fetch() == [{"id": 1}, {"id": 2}]
    assert "boards/gitlab/jobs" in seen["url"]
    assert "content=true" in seen["url"]


def test_404_gives_friendly_error_without_retry(mock_http, no_sleep):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx2.Response(404, json={"error": "not found"})

    mock_http(jobs, handler)
    with pytest.raises(GreenhouseError, match="No public Greenhouse job board.*nope"):
        fetch("nope")
    assert len(calls) == 1


def test_timeout_is_retried_then_reported(mock_http, no_sleep, log):
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx2.ConnectTimeout("slow", request=request)

    mock_http(jobs, handler)
    with pytest.raises(GreenhouseError, match="Could not reach Greenhouse"):
        fetch(log=log)
    assert len(calls) == GREENHOUSE_MAX_ATTEMPTS


def test_429_then_success_respects_retry_after(mock_http, no_sleep):
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx2.Response(429, headers={"retry-after": "7"})
        return httpx2.Response(200, json={"jobs": []})

    mock_http(jobs, handler)
    assert fetch() == []
    assert no_sleep[0] >= 7


def test_persistent_503_raises(mock_http, no_sleep):
    mock_http(jobs, lambda request: httpx2.Response(503))
    with pytest.raises(GreenhouseError, match="HTTP 503"):
        fetch()


def test_other_4xx_raises(mock_http, no_sleep):
    mock_http(jobs, lambda request: httpx2.Response(403))
    with pytest.raises(GreenhouseError, match="HTTP 403"):
        fetch()


@pytest.mark.parametrize("body", [{"jobs": "x"}, {}, [], {"jobs": None}])
def test_unexpected_json_shape(mock_http, no_sleep, body):
    mock_http(jobs, lambda request: httpx2.Response(200, json=body))
    with pytest.raises(GreenhouseError, match="Unexpected response"):
        fetch()


def test_non_json_body(mock_http, no_sleep):
    mock_http(jobs, lambda request: httpx2.Response(200, text="<html>"))
    with pytest.raises(GreenhouseError, match="not valid JSON"):
        fetch()
