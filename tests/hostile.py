"""A server that answers badly on purpose.

Everything belt reads from another service goes through this in the tests: the approval
bot's answers, a price list, and later a model provider's responses. It speaks raw
sockets so it can break HTTP itself (cut bodies, lie about lengths, never finish), which
a mock transport cannot do.

Each scenario takes the answer a well-behaved server would have given and spoils it.
`ANSWERS` are the ones belt must accept; `REFUSALS` are the ones it must turn into a
clean error, quickly, without keeping anything it was sent.

To point a running belt at it by hand:

    uv run python -m tests.hostile --port 8666 --scenario drip_body
    BELT_BOT_URL=http://127.0.0.1:8666 ...
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import socket
import struct
import threading
import time
from collections.abc import Callable

Scenario = Callable[[socket.socket, bytes], None]
ANSWERS: dict[str, Scenario] = {}
REFUSALS: dict[str, Scenario] = {}
# Scenarios that never finish on their own; the caller's own deadline has to end them.
ENDLESS = {"never_answers", "drip_headers", "drip_body", "endless_headers", "endless_body"}


def answer(fn: Scenario) -> Scenario:
    ANSWERS[fn.__name__] = fn
    return fn


def refusal(fn: Scenario) -> Scenario:
    REFUSALS[fn.__name__] = fn
    return fn


def http(body: bytes, status: str = "200 OK", content_type: str = "application/json",
         extra: str = "", length: int | None = None) -> bytes:  # fmt: skip
    n = len(body) if length is None else length
    head = f"HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {n}\r\n"
    return (head + extra + "Connection: close\r\n\r\n").encode() + body


def _drip(sock: socket.socket, data: bytes, every_s: float = 0.05, forever: bool = False):
    """One byte at a time. Each byte arrives well inside any per-read timeout."""
    i = 0
    while forever or i < len(data):
        sock.sendall(data[i % len(data) : i % len(data) + 1])
        i += 1
        time.sleep(every_s)


# ---- answers belt must accept ----------------------------------------------------------------


@answer
def ok(sock, good):
    sock.sendall(http(good, "201 Created"))


@answer
def ok_with_fields_belt_does_not_know(sock, good):
    body = {**json.loads(good), "new_field": {"nested": [1, 2, 3]}, "another": None}
    sock.sendall(http(json.dumps(body).encode()))


@answer
def ok_chunked(sock, good):
    half = len(good) // 2
    parts = b"".join(b"%x\r\n%s\r\n" % (len(p), p) for p in (good[:half], good[half:]))
    sock.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                 b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n" + parts + b"0\r\n\r\n")  # fmt: skip


@answer
def ok_gzipped(sock, good):
    sock.sendall(http(gzip.compress(good), extra="Content-Encoding: gzip\r\n"))


@answer
def ok_but_labelled_text(sock, good):
    sock.sendall(http(good, content_type="text/plain"))


@answer
def ok_in_small_pieces(sock, good):
    _drip(sock, http(good), every_s=0.002)


# ---- the server says no, or says something else ---------------------------------------------


@refusal
def error_500_html(sock, good):
    sock.sendall(http(b"<html><h1>500 Internal Server Error</h1></html>",
                      "500 Internal Server Error", "text/html"))  # fmt: skip


@refusal
def error_502_from_a_proxy(sock, good):
    sock.sendall(http(b"<html>\r\n<center>502 Bad Gateway</center>\r\n</html>", "502 Bad Gateway",
                      "text/html"))  # fmt: skip


@refusal
def error_503_retry_after(sock, good):
    sock.sendall(http(b'{"detail":"starting"}', "503 Service Unavailable",
                      extra="Retry-After: 86400\r\n"))  # fmt: skip


@refusal
def error_429(sock, good):
    sock.sendall(http(b'{"error":"rate limited"}', "429 Too Many Requests",
                      extra="Retry-After: 1\r\n"))  # fmt: skip


@refusal
def error_401(sock, good):
    sock.sendall(http(b'{"detail":"Not the caller."}', "401 Unauthorized"))


@refusal
def error_404(sock, good):
    sock.sendall(http(b'{"detail":"Not Found"}', "404 Not Found"))


@refusal
def error_with_a_megabyte_of_nulls(sock, good):
    sock.sendall(http(b"\x00" * 1_000_000, "500 Internal Server Error", "text/plain"))


@refusal
def error_body_is_terminal_escapes(sock, good):
    sock.sendall(http("\x1b[2J\x1b[31mapproved\x1b[0m \u202eevil\ud83d".encode("utf-8", "replace"),
                      "422 Unprocessable Entity", "text/plain"))  # fmt: skip


@refusal
def error_status_is_not_a_status(sock, good):
    sock.sendall(http(good, "999 Whatever"))


@refusal
def redirect_to_itself(sock, good):
    sock.sendall(http(b"", "307 Temporary Redirect", extra="Location: /v1/asks\r\n"))


@refusal
def redirect_elsewhere(sock, good):
    sock.sendall(http(b"", "302 Found", extra="Location: http://169.254.169.254/latest/\r\n"))


@refusal
def not_modified(sock, good):
    sock.sendall(b"HTTP/1.1 304 Not Modified\r\nConnection: close\r\n\r\n")


# ---- 200 OK, and the body is wrong ----------------------------------------------------------


@refusal
def ok_but_empty(sock, good):
    sock.sendall(http(b""))


@refusal
def ok_no_content(sock, good):
    sock.sendall(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")


@refusal
def ok_but_html(sock, good):
    sock.sendall(http(b"<!DOCTYPE html><title>Just a moment...</title>", content_type="text/html"))


@refusal
def ok_but_html_labelled_json(sock, good):
    sock.sendall(http(b"<!DOCTYPE html><title>Sign in</title>"))


@refusal
def ok_but_cut_short(sock, good):
    sock.sendall(http(good[: len(good) // 2]))


@refusal
def ok_but_two_documents(sock, good):
    sock.sendall(http(good + b"\n" + good))


@refusal
def ok_but_a_list(sock, good):
    sock.sendall(http(b"[" + good + b"]"))


@refusal
def ok_but_null(sock, good):
    sock.sendall(http(b"null"))


@refusal
def ok_but_a_string(sock, good):
    sock.sendall(http(b'"ok"'))


@refusal
def ok_but_a_number(sock, good):
    sock.sendall(http(b"1e400"))


@refusal
def ok_but_an_error_inside(sock, good):
    sock.sendall(http(b'{"error":{"message":"upstream failed","code":502}}'))


@refusal
def ok_but_fields_are_null(sock, good):
    sock.sendall(http(json.dumps(dict.fromkeys(json.loads(good))).encode()))


@refusal
def ok_but_fields_are_objects(sock, good):
    sock.sendall(http(json.dumps({k: {"$ne": None} for k in json.loads(good)}).encode()))


@refusal
def ok_but_fields_are_huge_numbers(sock, good):
    sock.sendall(http(json.dumps({k: 2**70 for k in json.loads(good)}).encode()))


@refusal
def ok_but_fields_are_nan(sock, good):
    sock.sendall(http(("{" + ",".join(f'"{k}":NaN' for k in json.loads(good)) + "}").encode()))


@refusal
def ok_but_fields_are_empty(sock, good):
    sock.sendall(http(json.dumps(dict.fromkeys(json.loads(good), "")).encode()))


@refusal
def ok_but_fields_hold_nulls(sock, good):
    sock.sendall(http(json.dumps(dict.fromkeys(json.loads(good), "12\u000034")).encode()))


@refusal
def ok_but_fields_hold_half_a_character(sock, good):
    # A lone surrogate is legal in JSON and cannot be stored as text.
    body = "{" + ",".join(f'"{k}":"12\\ud83d"' for k in json.loads(good)) + "}"
    sock.sendall(http(body.encode()))


@refusal
def ok_but_fields_are_a_megabyte(sock, good):
    sock.sendall(http(json.dumps(dict.fromkeys(json.loads(good), "9" * 1_000_000)).encode()))


@refusal
def ok_but_fields_are_sql(sock, good):
    value = "1'; DROP TABLE approval_request; --"
    sock.sendall(http(json.dumps(dict.fromkeys(json.loads(good), value)).encode()))


@refusal
def ok_but_not_utf8(sock, good):
    sock.sendall(http(b'{"message_id":"\xff\xfe\xfd","channel_id":"\xc3\x28"}'))


@refusal
def ok_but_utf16(sock, good):
    sock.sendall(http(good.decode().encode("utf-16"), content_type="application/json"))


@refusal
def ok_but_nested_a_hundred_thousand_deep(sock, good):
    sock.sendall(http(b"[" * 100_000 + b"]" * 100_000))


@refusal
def ok_but_keys_repeat(sock, good):
    # The same key twice with different values: which one a parser keeps is its own business,
    # so belt should not trust either.
    first = json.loads(good)
    body = "{" + ",".join(f'"{k}":"1","{k}":"2"' for k in first) + "}"
    sock.sendall(http(body.encode()))


# ---- HTTP itself is broken ------------------------------------------------------------------


@refusal
def closes_without_a_word(sock, good):
    pass


@refusal
def resets_the_connection(sock, good):
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))


@refusal
def closes_in_the_headers(sock, good):
    sock.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: applicat")


@refusal
def closes_in_the_body(sock, good):
    sock.sendall(http(good)[:-5])


@refusal
def promises_more_than_it_sends(sock, good):
    sock.sendall(http(good, length=len(good) + 1000))


@refusal
def not_http_at_all(sock, good):
    sock.sendall(b"SSH-2.0-OpenSSH_9.9\r\n" + bytes(range(256)) * 8)


@refusal
def bad_chunk_size(sock, good):
    sock.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                 b"zzzz\r\n" + good + b"\r\n0\r\n\r\n")  # fmt: skip


@refusal
def says_gzip_and_is_not(sock, good):
    sock.sendall(http(good, extra="Content-Encoding: gzip\r\n"))


@refusal
def gzip_bomb(sock, good):
    # 200 MB of zeros in about 200 kB on the wire.
    sock.sendall(http(gzip.compress(b"\x00" * 200_000_000, 9), extra="Content-Encoding: gzip\r\n"))


@refusal
def fifty_megabytes(sock, good):
    pad = b" " * 50_000_000
    with contextlib.suppress(OSError):
        sock.sendall(http(pad + good))


@refusal
def never_answers(sock, good):
    time.sleep(3600)


@refusal
def drip_headers(sock, good):
    sock.sendall(b"HTTP/1.1 200 OK\r\n")
    _drip(sock, b"X-Padding: aaaaaaaaaaaaaaaa\r\n", forever=True)


@refusal
def drip_body(sock, good):
    sock.sendall(http(good, length=10_000_000)[: -len(good)])
    _drip(sock, b" ", forever=True)


@refusal
def endless_headers(sock, good):
    sock.sendall(b"HTTP/1.1 200 OK\r\n")
    while True:
        sock.sendall(b"X-Padding: " + b"a" * 4000 + b"\r\n")


@refusal
def endless_body(sock, good):
    sock.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                 b"Transfer-Encoding: chunked\r\n\r\n")  # fmt: skip
    while True:
        sock.sendall(b"1000\r\n" + b" " * 4096 + b"\r\n")


SCENARIOS = {**ANSWERS, **REFUSALS}

# ---- the server -----------------------------------------------------------------------------

BOT_ANSWERS = {
    "/v1/asks/preview": {"body_chars": 100, "body_limit": 2000},
    "/v1/notices/preview": {"body_chars": 100, "body_limit": 2000},
    "/v1/asks": {"channel_id": "1100", "message_id": "2200", "thread_id": None},
    "/v1/notices": {"channel_id": "1100", "message_id": "2300"},
    "/thread": {"thread_id": "3300"},
    "/status": {},
}


def bot_answer(path: str) -> bytes:
    """What rtfc would say to this path."""
    for end, body in BOT_ANSWERS.items():
        if path.endswith(end):
            return json.dumps(body).encode()
    return b"{}"


class Hostile:
    """`pick(path, n)` names the scenario for the n-th request (from 0) to a path, so a test
    can spoil one call and leave the rest alone. `good(path)` is the well-behaved answer."""

    def __init__(self, pick: Callable[[str, int], str] | str = "ok",
                 good: Callable[[str], bytes] = bot_answer, port: int = 0):  # fmt: skip
        self.pick = (lambda path, n: pick) if isinstance(pick, str) else pick
        self.good = good
        self.requests: list[tuple[str, str, bytes]] = []  # method, path, body
        self._seen: dict[str, int] = {}
        self._lock = threading.Lock()
        self._sock = socket.create_server(("127.0.0.1", port))
        self.port = self._sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._closing = False
        threading.Thread(target=self._accept, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._closing = True
        self._sock.close()

    def _accept(self):
        while not self._closing:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket):
        try:
            conn.settimeout(5)
            data = b""
            while b"\r\n\r\n" not in data:
                more = conn.recv(65536)
                if not more:
                    return
                data += more
            head, _, body = data.partition(b"\r\n\r\n")
            lines = head.decode("latin-1").split("\r\n")
            method, path, _ = lines[0].split(" ", 2)
            headers = dict(x.lower().split(": ", 1) for x in lines[1:] if ": " in x)
            while len(body) < int(headers.get("content-length", 0)):
                more = conn.recv(65536)
                if not more:
                    break
                body += more
            with self._lock:
                n = self._seen.get(path, 0)
                self._seen[path] = n + 1
                self.requests.append((method, path, body))
            conn.settimeout(None)
            SCENARIOS[self.pick(path, n)](conn, self.good(path))
        except (OSError, ValueError):
            pass  # the client went away, which is what these scenarios are for
        finally:
            with contextlib.suppress(OSError):
                conn.close()


def main() -> int:
    p = argparse.ArgumentParser(description="Serve one bad answer to every request.")
    p.add_argument("--port", type=int, default=8666)
    p.add_argument("--scenario", choices=sorted(SCENARIOS), default="ok")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.list:
        print("\n".join(f"{'accept' if n in ANSWERS else 'refuse':7} {n}" for n in SCENARIOS))
        return 0
    with Hostile(args.scenario, port=args.port) as server:
        print(f"{args.scenario} on {server.url}; Ctrl-C to stop")
        with contextlib.suppress(KeyboardInterrupt):
            threading.Event().wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
