"""LP-15: let a client that is still sending an oversize body read its 413.

A server that answers early and closes while the body is still arriving makes the kernel reset the
connection, and the client can lose the answer. Both local servers (``service.server`` and
``service.review_server``) call ``drain_refused_body`` after sending their 413. A client slower or
larger than the two bounds can still lose its answer; that is accepted.
"""

from __future__ import annotations

import socket
import time
from http.server import BaseHTTPRequestHandler

DRAIN_MAX_BYTES = 8 << 20  # most bytes of a refused body read and thrown away
DRAIN_SECONDS = 10.0  # total deadline for that reading, not a limit per read
_BUFFER_BYTES = 64 * 1024


def drain_refused_body(handler: BaseHTTPRequestHandler, length: int) -> None:
    """Close the writing side, then discard the body until its end or a bound.

    Call inside the handler, after the answer, with ``close_connection`` set. Ends at the declared
    ``length``, the client's end, ``DRAIN_MAX_BYTES`` or ``DRAIN_SECONDS``, whichever comes first.
    A client that disconnects or falls silent raises nothing. Keeps nothing of the body.
    """
    deadline = time.monotonic() + DRAIN_SECONDS
    left = min(length, DRAIN_MAX_BYTES)
    buffer = memoryview(bytearray(_BUFFER_BYTES))
    try:
        handler.connection.shutdown(socket.SHUT_WR)
        while left > 0 and (seconds := deadline - time.monotonic()) > 0:
            handler.connection.settimeout(seconds)
            # rfile, not the socket: it may already hold the first bytes of the body.
            got = handler.rfile.readinto1(buffer[:left])
            if not got:
                return
            left -= got
    except OSError:  # the deadline passed, or the client went away
        return
