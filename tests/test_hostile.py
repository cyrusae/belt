"""belt against a server that answers badly (tests/hostile.py), and against bad taps.

The rule under test: whatever comes back, belt either has a usable answer or a clean
refusal, within its deadline, and its records say what really happened.
"""

import json
import time
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from belt import approvals, bot, prices
from belt.app import app
from belt.bot import BotError, HttpBot
from tests.hostile import ANSWERS, ENDLESS, REFUSALS, Hostile
from tests.test_approvals import NOW, lots, plan  # noqa: F401
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_linkers import repo  # noqa: F401

DEADLINE_S = 1.0


@pytest.fixture(autouse=True)
def short_deadline(monkeypatch):
    monkeypatch.setattr(bot, "DEADLINE_S", DEADLINE_S)


ASK = {"request_id": "r1", "content_hash": "ab" * 32}

# ---- the bot client alone -------------------------------------------------------------------


@pytest.mark.parametrize("scenario", sorted(ANSWERS))
def test_a_good_answer_is_accepted_however_it_is_delivered(scenario):
    with Hostile(scenario) as server:
        posted = HttpBot(server.url, "t").post_ask(ASK)
    assert posted["channel_id"] == "1100" and posted["message_id"] == "2200"


@pytest.mark.parametrize("scenario", sorted(REFUSALS))
def test_a_bad_answer_is_a_clean_refusal_within_the_deadline(scenario):
    with Hostile(scenario) as server:
        client = HttpBot(server.url, "t")
        for call in (
            lambda: client.post_ask(ASK),
            lambda: client.preview_ask(ASK),
            lambda: client.post_thread("2200", "1100", []),
        ):
            started = time.monotonic()
            with pytest.raises(BotError) as refused:
                call()
            # A post is tried twice when no answer comes back, so twice the deadline.
            assert time.monotonic() - started < 2 * DEADLINE_S + 1.5
            text = str(refused.value)
            assert len(text) < 600 and text.isprintable()


@pytest.mark.parametrize(
    "scenario",
    ["error_500_html", "ok_but_html", "ok_but_cut_short", "ok_but_an_error_inside",
     "closes_without_a_word", "redirect_elsewhere", "not_modified", "drip_body"],
)  # fmt: skip
def test_a_status_update_that_fails_says_so(scenario):
    with Hostile(scenario) as server, pytest.raises(BotError):
        HttpBot(server.url, "t").put_status("2200", {})


@pytest.mark.parametrize("scenario", ["ok_but_empty", "ok_no_content"])
def test_a_status_update_expects_nothing_back(scenario):
    with Hostile(scenario) as server:
        HttpBot(server.url, "t").put_status("2200", {})


def test_a_lost_answer_is_asked_for_once_more_with_the_same_bytes():
    with Hostile(lambda path, n: "closes_without_a_word" if n == 0 else "ok") as server:
        assert HttpBot(server.url, "t").post_ask(ASK)["message_id"] == "2200"
        assert len(server.requests) == 2 and server.requests[0] == server.requests[1]


# ---- the approval pipeline through a bad bot ------------------------------------------------


def spoil(path_end: str, scenario: str):
    return lambda path, n: scenario if path.endswith(path_end) else "ok"


@pytest.mark.parametrize("scenario", sorted(set(REFUSALS) - ENDLESS) + ["drip_body"])
def test_a_card_that_was_not_posted_leaves_nothing_pending(conn, lots, scenario):  # noqa: F811
    plan_id = plan(conn, lots)
    with Hostile(spoil("/v1/asks", scenario)) as server, pytest.raises(BotError):
        approvals.request_approval(conn, HttpBot(server.url, "t"), plan_id, now=NOW)
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "draft"
    status, note = conn.execute("SELECT status, note FROM approval_request").fetchone()
    assert status == "cancelled" and note.startswith("not posted")
    assert not approvals.may_start(conn, lots[0])[0]

    # And the same plan can be asked about again once the bot is well.
    with Hostile("ok") as server:
        approvals.request_approval(conn, HttpBot(server.url, "t"), plan_id, now=NOW)
    assert count(conn, "SELECT message_id FROM approval_request WHERE status = 'pending'") == "2200"


@pytest.mark.parametrize("scenario", sorted(set(REFUSALS) - ENDLESS) + ["never_answers"])
def test_a_broken_preview_does_not_stop_the_card(conn, lots, scenario):  # noqa: F811
    plan_id = plan(conn, lots)
    with Hostile(spoil("/preview", scenario)) as server:
        approvals.request_approval(conn, HttpBot(server.url, "t"), plan_id, now=NOW)
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "pending"
    assert count(conn, "SELECT message_id FROM approval_request") == "2200"


@pytest.mark.parametrize(
    "scenario", ["error_500_html", "ok_but_html", "error_with_a_megabyte_of_nulls", "drip_body"]
)
def test_a_cancel_is_recorded_even_if_the_card_cannot_change(conn, lots, scenario):  # noqa: F811
    plan_id = plan(conn, lots)
    with Hostile("ok") as server:
        approvals.request_approval(conn, HttpBot(server.url, "t"), plan_id, now=NOW)
    with Hostile(scenario) as server:
        approvals.cancel_plan(conn, HttpBot(server.url, "t"), plan_id, reason="changed my mind")
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "cancelled"
    assert count(conn, "SELECT status FROM approval_request") == "cancelled"


# ---- bad taps -------------------------------------------------------------------------------


@pytest.fixture
def pending(conn, lots, monkeypatch):  # noqa: F811
    info = conn.info
    monkeypatch.setenv(
        "BELT_DSN",
        f"postgresql://{info.user}:{info.password}@{info.host}:{info.port}/{info.dbname}",
    )
    monkeypatch.setenv("BELT_TAP_TOKEN", "from-the-bot")
    plan_id = plan(conn, lots)
    with Hostile("ok") as server:
        request_id = approvals.request_approval(conn, HttpBot(server.url, "t"), plan_id)
    digest = count(conn, "SELECT content_hash FROM approval_request")
    client = TestClient(app, raise_server_exceptions=False)
    client.headers["Authorization"] = "Bearer from-the-bot"
    good = {"caller": "belt", "request_id": request_id, "hash_prefix": digest[:12],
            "action": "approve", "user_id": "42", "user_name": "cyrus",
            "tapped_at": datetime.now(UTC).isoformat(), "channel_id": "1100",
            "message_id": "2200"}  # fmt: skip
    return client, good, plan_id, digest


BAD_TAPS = {
    "empty hash prefix": {"hash_prefix": ""},
    "one-character hash prefix": lambda good: {"hash_prefix": good["hash_prefix"][:1]},
    "short hash prefix": lambda good: {"hash_prefix": good["hash_prefix"][:11]},
    "wrong hash prefix": {"hash_prefix": "0" * 12},
    "hash prefix with a wildcard": {"hash_prefix": "%"},
    "hash prefix null": {"hash_prefix": None},
    "hash prefix a list": lambda good: {"hash_prefix": [good["hash_prefix"]]},
    "hash prefix with a NUL": lambda good: {"hash_prefix": good["hash_prefix"][:11] + "\x00"},
    "unknown request": {"request_id": "p999-000000000000"},
    "request id with a NUL": lambda good: {"request_id": good["request_id"] + "\x00"},
    "request id a megabyte long": {"request_id": "p" * 1_000_000},
    "request id as SQL": {"request_id": "x' OR '1'='1"},
    "request id with a lone surrogate": {"request_id": "p1-\ud83d"},
    "action in capitals": {"action": "APPROVE"},
    "action with spaces": {"action": " approve "},
    "action unknown": {"action": "approve_all_forever"},
    "action a megabyte long": {"action": "a" * 1_000_000},
    "action null": {"action": None},
    "user id missing": {"user_id": None},
    "user id empty": {"user_id": ""},
    "user id with a NUL": {"user_id": "4\x002"},
    "user name with a NUL": {"user_name": "cy\x00rus"},
    "tapped at is not a time": {"tapped_at": "yesterday-ish"},
    "tapped at is a number too big": {"tapped_at": 1e300},
    "from another caller": {"caller": "homelab-gate"},
}


@pytest.mark.parametrize("name", sorted(BAD_TAPS))
def test_a_bad_tap_approves_nothing_and_is_not_a_crash(conn, pending, name):  # noqa: F811
    client, good, plan_id, _ = pending
    change = BAD_TAPS[name]
    body = json.dumps({**good, **(change(good) if callable(change) else change)})
    answered = client.post("/approvals/taps", content=body,
                           headers={"Content-Type": "application/json"})  # fmt: skip
    assert answered.status_code < 500, answered.text[:300]
    conn.rollback()
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "pending"
    assert count(conn, "SELECT status FROM approval_request") == "pending"
    # belt is still working afterwards: the real tap goes through.
    assert client.post("/approvals/taps", json=good).json()["status"] == "approved"


BAD_BODIES = {
    "not json": b"approve please",
    "a list": b"[]",
    "null": b"null",
    "cut short": b'{"caller": "belt", "request_id": "p1',
    "nested deep": b"[" * 100_000 + b"]" * 100_000,
    "not utf-8": b'{"caller": "\xff\xfe"}',
    "empty": b"",
}


@pytest.mark.parametrize("name", sorted(BAD_BODIES))
def test_a_tap_that_is_not_a_tap_is_refused(conn, pending, name):  # noqa: F811
    client, _, plan_id, _ = pending
    answered = client.post("/approvals/taps", content=BAD_BODIES[name],
                           headers={"Content-Type": "application/json"})  # fmt: skip
    assert 400 <= answered.status_code < 500
    conn.rollback()
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "pending"


def test_a_huge_request_is_refused_before_it_is_read(pending):
    client, good, _, _ = pending
    big = json.dumps({**good, "user_name": "a" * 5_000_000})
    assert client.post("/approvals/taps", content=big,
                       headers={"Content-Type": "application/json"}).status_code == 413  # fmt: skip

    def chunks():  # no declared length, so only counting what arrives can stop it
        for _ in range(500):
            yield b" " * 10_000
        yield json.dumps(good).encode()

    answered = client.post("/approvals/taps", content=chunks(),
                           headers={"Content-Type": "application/json"})  # fmt: skip
    assert answered.status_code in (400, 413)


def test_approve_and_deny_at_the_same_moment_give_one_decision(conn, pending):  # noqa: F811
    from concurrent.futures import ThreadPoolExecutor

    client, good, plan_id, _ = pending
    taps = [{**good, "action": a, "user_id": str(i)} for i, a in enumerate(["approve", "deny"] * 8)]
    with ThreadPoolExecutor(16) as pool:
        answers = list(pool.map(lambda t: client.post("/approvals/taps", json=t), taps))
    assert all(a.status_code == 200 for a in answers)
    conn.rollback()
    assert count(conn, "SELECT count(*) FROM approval_tap WHERE result = 'applied'") == 1
    decided = count(conn, "SELECT status FROM approval_request")
    assert decided in ("approved", "denied")
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == decided
    assert {a.json()["status"] for a in answers} == {decided}


# ---- a bad price list -----------------------------------------------------------------------


def listing(rows) -> bytes:
    return json.dumps({"data": rows}).encode()


GOOD_ROW = {"id": "vendor/model", "pricing": {"prompt": "0.000001", "completion": "0.000002"}}
BAD_ROWS = {
    "infinite": {"prompt": "Infinity", "completion": "0.000002"},
    "not a number": {"prompt": "NaN", "completion": "NaN"},
    "signalling nan": {"prompt": "sNaN", "completion": "0"},
    "negative": {"prompt": "-1", "completion": "-1"},
    "absurdly large": {"prompt": "1e30", "completion": "1"},
    "a dollar a token": {"prompt": "1", "completion": "1"},
    "too many digits": {"prompt": "0." + "1" * 5000, "completion": "0"},
    "a list": {"prompt": [1], "completion": {"a": 1}},
    "booleans": {"prompt": True, "completion": False},
    "missing": {},
    "words": {"prompt": "free", "completion": "call us"},
}


@pytest.mark.parametrize("name", sorted(BAD_ROWS))
def test_a_bad_price_is_skipped_and_the_good_ones_kept(conn, name):  # noqa: F811
    rows = [{"id": "bad/model", "pricing": BAD_ROWS[name]}, GOOD_ROW]
    with Hostile("ok", good=lambda path: listing(rows)) as server:
        assert prices.fetch_openrouter(conn, url=server.url) == 1
    assert prices.lookup(conn, "openrouter", "bad/model") is None
    assert prices.lookup(conn, "openrouter", "vendor/model")["prompt_usd"] == Decimal("0.000001")


@pytest.mark.parametrize(
    "rows",
    [
        [None, 7, "row", [], GOOD_ROW],
        [{"pricing": GOOD_ROW["pricing"]}, {"id": None, "pricing": GOOD_ROW["pricing"]}, GOOD_ROW],
        [{"id": "a\x00b", "pricing": GOOD_ROW["pricing"]}, GOOD_ROW],
        [{"id": "x" * 100_000, "pricing": GOOD_ROW["pricing"]}, GOOD_ROW],
        [{"id": ["vendor/model"], "pricing": GOOD_ROW["pricing"]}, GOOD_ROW],
        [{"id": "no/pricing", "pricing": "ask"}, GOOD_ROW],
    ],
)
def test_rows_that_are_not_rows_are_skipped(conn, rows):  # noqa: F811
    with Hostile("ok", good=lambda path: listing(rows)) as server:
        assert prices.fetch_openrouter(conn, url=server.url) == 1


@pytest.mark.parametrize("scenario", sorted(REFUSALS))
def test_a_bad_price_list_records_nothing(conn, scenario, monkeypatch):  # noqa: F811
    monkeypatch.setattr(prices, "DEADLINE_S", DEADLINE_S)
    with Hostile(scenario, good=lambda path: listing([GOOD_ROW])) as server:
        started = time.monotonic()
        with pytest.raises(prices.PriceListError):
            prices.fetch_openrouter(conn, url=server.url)
        assert time.monotonic() - started < DEADLINE_S + 1.5
    assert count(conn, "SELECT count(*) FROM price") == 0
