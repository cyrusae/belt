"""Client for the approval bot (cyrusae/rtfc). belt computes the card; the bot delivers it.

The bodies here follow rtfc's contract (rtfc/src/rtfc/contract.py). `Bot` is the interface
the approval code uses, so tests can stand in a fake.
"""

from __future__ import annotations

import os
from typing import Protocol

import httpx2 as httpx

TIMEOUT_S = 15.0


class BotError(RuntimeError):
    """The bot refused or could not be reached. The request stays pending and unposted."""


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

    def _call(self, method: str, path: str, body: dict, retry: bool = False) -> dict:
        """`retry` sends the same request once more if the first gets no answer. rtfc makes
        that safe for posting a card: the same card sent again within a few minutes returns
        the first card instead of posting a second (rtfc docs/CONTRACT.md)."""
        headers = {"Authorization": f"Bearer {self.token}"}
        last = 1 if retry else 0
        for attempt in range(last + 1):
            try:
                with httpx.Client(transport=self.transport, timeout=TIMEOUT_S) as client:
                    response = client.request(method, self.base_url + path, json=body,
                                              headers=headers)  # fmt: skip
            except httpx.HTTPError as error:
                if attempt == last:
                    raise BotError(f"approval bot unreachable: {error!r}") from error
                continue
            break  # any answer ends it: a 5xx from rtfc is not retried (it may have
            # removed a half-posted card, and the retry is built for lost answers)
        if response.status_code >= 400:
            raise BotError(f"approval bot answered {response.status_code}: {response.text[:300]}")
        return response.json() if response.content else {}

    def post_ask(self, ask: dict) -> dict:
        return self._call("POST", "/v1/asks", ask, retry=True)

    def preview_ask(self, ask: dict) -> dict:
        """What the card would look like and how long it is. Posts nothing."""
        return self._call("POST", "/v1/asks/preview", ask)

    def post_notice(self, notice: dict) -> dict:
        return self._call("POST", "/v1/notices", notice, retry=True)

    def put_status(self, message_id: str, update: dict) -> None:
        self._call("PUT", f"/v1/messages/{message_id}/status", update)

    def post_thread(self, message_id: str, channel_id: str, sections: list[dict]) -> dict:
        return self._call("POST", f"/v1/messages/{message_id}/thread",
                          {"channel_id": channel_id, "sections": sections})  # fmt: skip
