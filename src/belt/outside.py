"""Reading an answer from another service without trusting it.

Everything belt fetches goes through `fetch_json`: the approval bot's answers, price lists,
and (when the runner exists) model providers. It promises three things the HTTP library
does not on its own:

- one deadline for the whole exchange, so an answer that arrives a byte at a time ends;
- a cap on how much is read, counted after decompression;
- the body is one JSON object in UTF-8, with no repeated keys and no NaN, or it is refused.

It never follows a redirect: belt sends tokens, and they go only where they were addressed.
"""

from __future__ import annotations

import asyncio
import json

import httpx2 as httpx

MAX_BYTES = 1_000_000
SHOWN_CHARS = 300


class OutsideError(RuntimeError):
    """The other service did not give a usable answer.

    `status` is the HTTP status if one arrived. `answered` is False when nothing usable
    came back at all (no connection, cut off, out of time), which is the only case where
    sending the same request again is reasonable.
    """

    def __init__(self, message: str, status: int | None = None, answered: bool = True,
                 reached: bool = True):  # fmt: skip
        super().__init__(message)
        self.status, self.answered = status, answered
        # False only when no connection was made, so the request cannot have been acted on.
        self.reached = reached


def shown(text: str, limit: int = SHOWN_CHARS) -> str:
    """Text from outside, made safe to put in an error message, a log line or a card."""
    return "".join(c if c.isprintable() else "?" for c in text[:limit])


def _no_constants(name: str):
    raise ValueError(f"{name} is not JSON")


def _no_repeats(pairs: list[tuple[str, object]]) -> dict:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key appears twice")
    return out


def parse_object(raw: bytes) -> dict:
    """One JSON object, strictly. Raises ValueError with a short reason."""
    try:
        value = json.loads(raw.decode("utf-8"), parse_constant=_no_constants,
                           object_pairs_hook=_no_repeats)  # fmt: skip
    except RecursionError:
        raise ValueError("nested too deeply") from None
    except UnicodeDecodeError:
        raise ValueError("not UTF-8") from None
    if not isinstance(value, dict):
        raise ValueError(f"a JSON {type(value).__name__}, not an object")  # noqa: TRY004
    return value


async def _exchange(method, url, headers, body, transport, max_bytes) -> tuple[int, bytes]:
    async with (
        httpx.AsyncClient(transport=transport, follow_redirects=False, timeout=None) as client,
        client.stream(method, url, json=body, headers=headers) as response,
    ):
        raw = bytearray()
        async for piece in response.aiter_bytes():
            raw += piece
            if len(raw) > max_bytes:
                # Stop reading. An error answer keeps what fits, so it can be quoted.
                if response.status_code < 400:
                    raise OutsideError(f"answered with more than {max_bytes:,} bytes",
                                       response.status_code)  # fmt: skip
                break
        return response.status_code, bytes(raw[:max_bytes])


def _fetch(method: str, url: str, deadline_s: float, headers, body, transport,
           max_bytes: int) -> tuple[int, bytes]:  # fmt: skip
    """One request; the status and the bytes of a 2xx answer, or OutsideError."""

    async def within_deadline():
        return await asyncio.wait_for(
            _exchange(method, url, headers, body, transport, max_bytes), deadline_s
        )

    try:
        status, raw = asyncio.run(within_deadline())
    except TimeoutError:
        raise OutsideError(f"no complete answer within {deadline_s:g} s", answered=False) from None
    except httpx.DecodingError as error:
        raise OutsideError(f"unreadable answer: {shown(repr(error))}") from None
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.UnsupportedProtocol,
            httpx.InvalidURL) as error:  # fmt: skip
        raise OutsideError(f"unreachable: {shown(repr(error))}", answered=False,
                           reached=False) from None  # fmt: skip
    except httpx.HTTPError as error:
        raise OutsideError(f"unreachable: {shown(repr(error))}", answered=False) from None

    if status >= 400:
        text = shown(raw[: SHOWN_CHARS * 4].decode("utf-8", "replace"))
        raise OutsideError(f"answered {status}: {text}", status)
    if not 200 <= status < 300:
        raise OutsideError(f"answered {status}, which is neither success nor a refusal", status)
    return status, raw


def fetch_lines(method: str, url: str, *, deadline_s: float, headers: dict | None = None,
                transport=None, max_bytes: int = MAX_BYTES) -> list[dict]:  # fmt: skip
    """As fetch_json, for an answer that is one JSON object on each line. Every line has
    to be an object: a file that is partly unreadable is not read at all, so half an
    answer is never taken for the whole."""
    status, raw = _fetch(method, url, deadline_s, headers, None, transport, max_bytes)
    found = []
    for n, line in enumerate(raw.split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            found.append(parse_object(line))
        except ValueError as reason:
            raise OutsideError(f"answered {status} but line {n} is {reason}", status) from None
    return found


def fetch_json(method: str, url: str, *, deadline_s: float, headers: dict | None = None,
               body: dict | None = None, transport=None, max_bytes: int = MAX_BYTES,
               empty_ok: bool = False) -> dict:  # fmt: skip
    """Send one request and return the JSON object that came back, or raise OutsideError.

    Call it from ordinary (non-async) code only; it runs its own event loop so that the
    deadline can cut off a read that is still trickling in.
    """
    status, raw = _fetch(method, url, deadline_s, headers, body, transport, max_bytes)
    if not raw.strip():
        if empty_ok:
            return {}
        raise OutsideError(f"answered {status} with nothing in it", status)
    try:
        return parse_object(raw)
    except ValueError as reason:
        raise OutsideError(f"answered {status} but the body is {reason}", status) from None
