"""Every way an SDK call fails in transport raises one of ``turnstone.sdk.REQUEST_FAILURES``."""

import httpx2
import pytest

from tests._http_failure_cases import UNREACHABLE_REPLIES, redirect_to
from turnstone.sdk import REQUEST_FAILURES, TurnstoneAPIError
from turnstone.sdk._base import _BaseClient


async def _drain(stream):
    async for _ in stream:
        pass


@pytest.mark.anyio
@UNREACHABLE_REPLIES
@pytest.mark.parametrize(
    "call",
    [
        lambda client: client._request("GET", "/v1/api/health"),
        lambda client: client._request_bytes("GET", "/v1/api/health"),
        lambda client: _drain(client._stream_sse("/v1/api/events/global")),
    ],
    ids=["request", "request-bytes", "stream-sse"],
)
async def test_a_request_that_fails_raises_one_of_request_failures(reply, call):
    transport = httpx2.MockTransport(reply)
    async with httpx2.AsyncClient(transport=transport, base_url="http://node.example") as http:
        with pytest.raises(REQUEST_FAILURES):
            await call(_BaseClient(httpx_client=http))


@pytest.mark.anyio
@pytest.mark.parametrize("location", ["http:foo", "https://node.example/v1/x"])
@pytest.mark.parametrize(
    "call",
    [
        lambda client: client._request("GET", "/v1/api/health"),
        lambda client: client._request_bytes("GET", "/v1/api/health"),
    ],
    ids=["request", "request-bytes"],
)
async def test_a_redirect_a_supplied_client_does_not_follow_is_an_api_error(location, call):
    # A client the caller supplies doesn't follow redirects unless it was built to, and httpx2
    # returns a 3xx as a reply even when it can't resolve the Location.
    transport = httpx2.MockTransport(redirect_to(location))
    async with httpx2.AsyncClient(transport=transport, base_url="http://node.example") as http:
        with pytest.raises(TurnstoneAPIError) as caught:
            await call(_BaseClient(httpx_client=http))
    assert caught.value.status_code == 302


@pytest.mark.anyio
async def test_an_event_stream_answered_with_an_unresolvable_redirect_is_a_request_failure():
    transport = httpx2.MockTransport(redirect_to("http:foo"))
    async with httpx2.AsyncClient(transport=transport, base_url="http://node.example") as http:
        with pytest.raises(REQUEST_FAILURES):
            await _drain(_BaseClient(httpx_client=http)._stream_sse("/v1/api/events/global"))
