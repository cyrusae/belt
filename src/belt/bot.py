"""Client for the approval bot (cyrusae/rtfc). belt computes the card; the bot delivers it.

The bodies here follow rtfc's contract (rtfc/src/rtfc/contract.py). `Bot` is the interface
the approval code uses, so tests can stand in a fake.
"""

from __future__ import annotations

import os
import re
from typing import Protocol

from belt import telemetry
from belt.outside import OutsideError, fetch_json, shown

DEADLINE_S = 15.0  # for one whole exchange, however slowly the answer arrives
_DISCORD_ID = re.compile(r"[0-9]{1,20}")


class BotError(RuntimeError):
    """The bot refused, could not be reached, or answered with something belt cannot use.
    The request stays pending and unposted. `status` is the HTTP status, if there was one."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _ids(answer: dict, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> dict:
    """Keep only the Discord ids belt asked for, and only if they look like Discord ids.
    These are stored and sent back to the bot in later requests, so nothing else passes."""
    out = {}
    for key in required + optional:
        value = answer.get(key)
        if value is None and key in optional:
            out[key] = None
        elif isinstance(value, str) and _DISCORD_ID.fullmatch(value):
            out[key] = value
        else:
            raise BotError(f"approval bot's answer has no usable {key}: {shown(repr(value), 60)}")
    return out


class Bot(Protocol):
    def post_ask(self, ask: dict) -> dict: ...
    def preview_ask(self, ask: dict) -> dict: ...
    def post_notice(self, notice: dict) -> dict: ...
    def put_status(self, message_id: str, update: dict) -> None: ...
    def post_thread(self, message_id: str, channel_id: str, sections: list[dict]) -> dict: ...


class HttpBot:
    def __init__(self, base_url: str | None = None, token: str | None = None, transport=None):
        self.base_url = (base_url or os.environ["BELT_BOT_URL"]).rstrip("/")
        self.token = token or os.environ["BELT_BOT_TOKEN"]
        self.transport = transport

    def _call(self, method: str, path: str, body: dict, retry: bool = False,
              empty_ok: bool = False) -> dict:  # fmt: skip
        """`retry` sends the same request once more if the first gets no answer. rtfc makes
        that safe for posting a card: the same card sent again within a few minutes returns
        the first card instead of posting a second (rtfc docs/CONTRACT.md)."""
        headers = {"Authorization": f"Bearer {self.token}"}
        last = 1 if retry else 0
        operation = path.rstrip("/").rsplit("/", 1)[-1]  # asks, notices, preview, status, thread
        url = self.base_url + path
        with telemetry.bot_span(operation, method, url, headers) as result:
            for attempt in range(last + 1):
                try:
                    answer = fetch_json(method, url, deadline_s=DEADLINE_S, headers=headers,
                                        body=body, transport=self.transport, empty_ok=empty_ok)  # fmt: skip
                    result["outcome"] = "ok"
                    return answer
                except OutsideError as error:
                    # Any answer ends it: a 5xx from rtfc is not retried (it may have removed
                    # a half-posted card, and the retry is built for lost answers).
                    if error.answered or attempt == last:
                        result["outcome"] = (f"refused_{error.status}" if error.status
                                             else "unusable" if error.answered else "no_answer")  # fmt: skip
                        raise BotError(f"approval bot {error}", error.status) from error
        raise AssertionError("unreachable")

    def _post_card(self, path: str, card: dict) -> dict:
        """Post a card. If it was to be a reply and the bot does not know the card it
        replies to (that card is in another channel, or is gone), post it on its own:
        a card in the wrong place under nothing beats no card."""
        try:
            return self._call("POST", path, card, retry=True)
        except BotError as error:
            if error.status != 404 or "reply_to" not in card or "reply_to" not in str(error):
                raise
        return self._call("POST", path, {k: v for k, v in card.items() if k != "reply_to"},
                          retry=True)  # fmt: skip

    def post_ask(self, ask: dict) -> dict:
        return _ids(self._post_card("/v1/asks", ask),
                    ("channel_id", "message_id"), ("thread_id",))  # fmt: skip

    def preview_ask(self, ask: dict) -> dict:
        """What the card would look like and how long it is. Posts nothing."""
        answer = self._call("POST", "/v1/asks/preview", ask)
        chars = answer.get("body_chars")
        if type(chars) is not int or not 0 <= chars < 1_000_000:
            raise BotError("approval bot's preview has no usable body_chars")
        return answer

    def post_notice(self, notice: dict) -> dict:
        return _ids(self._post_card("/v1/notices", notice),
                    ("channel_id", "message_id"), ("thread_id",))  # fmt: skip

    def put_status(self, message_id: str, update: dict) -> None:
        answer = self._call("PUT", f"/v1/messages/{message_id}/status", update, empty_ok=True)
        if "error" in answer:
            raise BotError(f"approval bot answered with an error: {shown(repr(answer), 200)}")

    def post_thread(self, message_id: str, channel_id: str, sections: list[dict]) -> dict:
        return _ids(self._call("POST", f"/v1/messages/{message_id}/thread",
                               {"channel_id": channel_id, "sections": sections}),
                    ("thread_id",))  # fmt: skip


def from_env() -> Bot | None:
    """Whoever carries belt's questions to a person here: the approval bot, belt's own
    page (belt on one machine; see approve.py), or nobody."""
    if os.environ.get("BELT_APPROVALS") == "page":
        from belt.approve import PageBot

        return PageBot()
    if os.environ.get("BELT_BOT_URL") and os.environ.get("BELT_BOT_TOKEN"):
        return HttpBot()
    return None
