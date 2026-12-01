"""Replies that fail an httpx2 request, for the tests of each site that catches
``REQUEST_FAILURES``."""

from __future__ import annotations

import ssl
from typing import TYPE_CHECKING

import httpx2
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable


def refuse(request: httpx2.Request) -> httpx2.Response:
    """Refuse the connection, as a peer that isn't listening does."""
    raise httpx2.ConnectError("Connection refused", request=request)


def time_out_connecting(request: httpx2.Request) -> httpx2.Response:
    """Time out opening the connection, as a peer that drops the handshake does."""
    raise httpx2.ConnectTimeout("timed out", request=request)


def time_out_reading(request: httpx2.Request) -> httpx2.Response:
    """Time out waiting for the reply to a request the peer received."""
    raise httpx2.ReadTimeout("timed out", request=request)


def disconnect(request: httpx2.Request) -> httpx2.Response:
    """Close the connection without a reply, as a peer that stops mid-request does."""
    raise httpx2.RemoteProtocolError(
        "Server disconnected without sending a response.", request=request
    )


def redirect_to(location: str) -> Callable[[httpx2.Request], httpx2.Response]:
    """A 302 to *location*. A client that follows redirects fails on a Location it can't resolve;
    one that doesn't returns the 302 as a reply, unless the Location's host isn't valid IDNA, which
    fails both."""
    return lambda request: httpx2.Response(302, headers={"Location": location})


def refuse_the_certificate(request: httpx2.Request) -> httpx2.Response:
    """Fail the first read with the alert a TLS 1.3 server sends after the handshake when it refuses
    the client's certificate, which an async httpx2 client can pass on as a raw ``ssl.SSLError`` (a
    sync one maps it to ``ReadError``)."""
    raise ssl.SSLError(
        1, "[SSL: TLSV13_ALERT_CERTIFICATE_REQUIRED] tlsv13 alert certificate required"
    )


# A peer the client can't reach, a redirect whose host isn't valid IDNA (idna's IDNAError, a
# UnicodeError, which httpx2 raises even with redirects off) and a TLS alert on read: a site that
# catches REQUEST_FAILURES and treats every failure alike treats them alike.
_UNREACHABLE = [
    pytest.param(refuse, id="refused"),
    pytest.param(redirect_to("http://a..xn--b/"), id="not-idna-redirect"),
    pytest.param(refuse_the_certificate, id="tls-alert-on-read"),
]
UNREACHABLE_REPLIES = pytest.mark.parametrize("reply", _UNREACHABLE)

# The same, and a 3xx whose Location httpx2 can't resolve. A client that follows redirects fails on
# it with RemoteProtocolError; one that doesn't gets the 3xx as a reply, which a site that needs a
# 2xx refuses like any failure.
UNUSABLE_REPLIES = pytest.mark.parametrize(
    "reply", [*_UNREACHABLE, pytest.param(redirect_to("http:foo"), id="unparseable-redirect")]
)

# Sites that tell a request a Turnstone handler never got from one it may have acted on (see
# may_have_reached_server): failures to open the connection, and a 3xx reply whose Location names a
# host that isn't valid IDNA, which comes from something in front of the node; then failures after
# the request went out (a reply that never came, a connection closed without one, a TLS alert on
# read).
UNSENT_REPLIES = pytest.mark.parametrize(
    "reply",
    [refuse, time_out_connecting, redirect_to("http://a..xn--b/")],
    ids=["refused", "connect-timeout", "not-idna-redirect"],
)
MAYBE_PROCESSED_REPLIES = pytest.mark.parametrize(
    "reply",
    [time_out_reading, disconnect, refuse_the_certificate],
    ids=["read-timeout", "disconnected", "tls-alert-on-read"],
)
