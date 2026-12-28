"""Estimates and prices. Need Postgres."""

from decimal import Decimal

import httpx2 as httpx
import pytest

from belt import approvals, estimate, prices
from tests.test_approvals import NOW, FakeBot, flat
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_linkers import repo  # noqa: F401


def lot_of(conn, slug):  # noqa: F811
    return conn.execute(
        'SELECT l.id FROM lot l JOIN "order" o ON o.id = l.order_id WHERE o.slug = %s', (slug,)
    ).fetchone()[0]


@pytest.fixture
def fresh_lot(conn, repo):  # noqa: F811
    """A lot of two requests nobody has answered, 400 characters each (at most 216 tokens), limit 100 tokens."""
    order_id, setup_id, project_id = conn.execute(
        'SELECT o.id, o.setup_id, p.project_id FROM "order" o JOIN protocol p '
        "ON p.id = o.protocol_id WHERE o.slug = 'exp1-gen-m1'"
    ).fetchone()
    lot_id = conn.execute(
        "INSERT INTO lot (order_id, content_hash, hash_scheme, params, n_items) "
        "VALUES (%s, 'fresh', 't', %s, 2) RETURNING id",
        (order_id, '{"max_tokens": 100}'),
    ).fetchone()[0]
    for i in range(2):
        request_id = conn.execute(
            "INSERT INTO request (project_id, setup_id, hash_scheme, request_hash, body) "
            "VALUES (%s, %s, 't', %s, %s) RETURNING id",
            (
                project_id,
                setup_id,
                f"fresh{i}",
                '{"messages": [{"role": "user", "content": "' + "x" * 400 + '"}]}',
            ),
        ).fetchone()[0]
        conn.execute("INSERT INTO lot_item (lot_id, request_id, item_key) VALUES (%s, %s, %s)",
                     (lot_id, request_id, f"w{i}"))  # fmt: skip
    conn.commit()
    return lot_id


def test_worst_case_uses_the_whole_output_limit(conn, fresh_lot):  # noqa: F811
    assert estimate.estimate_lot(conn, fresh_lot)["priced"] is False
    prices.record(conn, "hf", "lab/Subject-1", Decimal("0.000001"), Decimal("0.000002"), "test")
    est = estimate.estimate_lot(conn, fresh_lot)
    assert (est["to_send"], est["input_tokens"], est["worst_output_tokens"]) == (2, 432, 200)
    assert Decimal(est["worst_usd"]) == Decimal("0.0009")  # 432 x $1/M + 200 x $2/M, up
    assert est["price"]["origin"] == "test" and est["price"]["completion_usd_per_mtok"] == "2"
    assert est["typical_from"] == "half the output limit"
    # Once the order has answers with token counts, the typical figure comes from those.
    conn.execute("UPDATE response SET prompt_tokens = 50, completion_tokens = 10")
    est = estimate.estimate_lot(conn, fresh_lot)
    assert "earlier responses in this order" in est["typical_from"]
    assert Decimal(est["typical_usd"]) == Decimal("0.0002")  # 2 x (50 x $1/M + 10 x $2/M), up
    assert Decimal(est["worst_usd"]) == Decimal("0.0009")


def test_requests_already_answered_cost_nothing(conn, repo):  # noqa: F811
    prices.record(conn, "hf", "lab/Subject-1", Decimal("0.000001"), Decimal("0.000002"), "test")
    est = estimate.estimate_lot(conn, lot_of(conn, "exp1-gen-m1"))
    assert est["already_answered"] == 2 and est["to_send"] == 0
    assert Decimal(est["worst_usd"]) == 0


def test_a_newer_and_a_more_specific_price_win(conn, repo):  # noqa: F811
    prices.record(conn, "hf", "m", 1, 1, "old")
    prices.record(conn, "hf", "m", 2, 2, "new")
    assert prices.lookup(conn, "hf", "m")["origin"] == "new"
    prices.record(conn, "hf", "m", 3, 3, "pinned", inference_provider="x")
    prices.record(conn, "hf", "m", 4, 4, "newest general")
    assert prices.lookup(conn, "hf", "m", "x")["origin"] == "pinned"
    assert prices.lookup(conn, "hf", "m", "y")["origin"] == "newest general"
    assert prices.lookup(conn, "hf", "other") is None


def test_fetch_openrouter_records_listed_prices(conn, repo):  # noqa: F811
    listing = {"data": [
        {"id": "a/one", "pricing": {"prompt": "0.000001", "completion": "0.000004"}},
        {"id": "a/varies", "pricing": {"prompt": "-1", "completion": "-1"}},
        {"id": "a/broken", "pricing": {}},
    ]}  # fmt: skip
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=listing))
    assert prices.fetch_openrouter(conn, transport) == 1
    assert prices.lookup(conn, "openrouter", "a/one")["completion_usd"] == Decimal("0.000004")


def test_an_allocation_left_out_defaults_to_belts_worst_case(conn, fresh_lot):  # noqa: F811
    lots = [{"lot_id": fresh_lot}]
    with pytest.raises(approvals.NotAllowed, match="belt has no price for lab/Subject-1 via hf"):
        approvals.create_plan(conn, "study", lots, 5, note="n")
    prices.record(conn, "hf", "lab/Subject-1", Decimal("0.000001"), Decimal("0.000002"), "test")
    plan_id = approvals.create_plan(conn, "study", lots, 5, note="n")
    allocation, stored = conn.execute(
        "SELECT allocation_usd, estimate FROM plan_lot WHERE plan_id = %s", (plan_id,)
    ).fetchone()
    assert allocation == Decimal("0.0009") and stored["price"]["origin"] == "test"
    bot = FakeBot()
    approvals.request_approval(conn, bot, plan_id, now=NOW)
    head = flat(bot.asks[0]["sections"][0])
    assert "Worst case $0.01 or under; belt's estimate, at full price\nExpected $0.01 or under" in head


def test_mode_halves_the_expected_cost_but_not_the_worst_case(conn, fresh_lot):  # noqa: F811
    prices.record(conn, "hf", "lab/Subject-1", Decimal("0.001"), Decimal("0.002"), "test")
    sync = estimate.estimate_lot(conn, fresh_lot)
    flex = estimate.estimate_lot(conn, fresh_lot, mode="flex")
    assert flex["worst_usd"] == sync["worst_usd"] == "0.8320"
    assert Decimal(flex["expected_usd"]) * 2 == Decimal(sync["expected_usd"])
    # The mode is part of what a plan's approval covers, and shows on the card and in a diff.
    a = approvals.create_plan(conn, "study", [{"lot_id": fresh_lot}], 5, note="n")
    b = approvals.create_plan(conn, "study", [{"lot_id": fresh_lot, "mode": "flex"}], 5,
                              note="n", supersedes=a)  # fmt: skip
    assert a != b
    bot = FakeBot()
    approvals.request_approval(conn, bot, a, now=NOW)
    approvals.request_approval(conn, bot, b, now=NOW)
    text = "\n".join(flat(s) for s in bot.asks[1]["sections"])
    assert "Sent as 1 flex" in text and "sent as sync -> flex" in text
    assert bot.asks[1]["reply_to"] == "m1"  # posted under the card it replaces
    with pytest.raises(approvals.NotAllowed, match="sync, flex or batch"):
        approvals.create_plan(conn, "study", [{"lot_id": fresh_lot, "mode": "later"}], 5, note="n")


def test_a_plan_with_no_prices_says_whose_figures_it_shows(conn, repo):  # noqa: F811
    bot = FakeBot()
    lot = lot_of(conn, "exp1-gen-m1")
    plan_id = approvals.create_plan(
        conn, "study", [{"lot_id": lot, "allocation_usd": 1}], 5, note="n"
    )
    approvals.request_approval(conn, bot, plan_id, now=NOW)
    assert "allocations are the requester's figures" in flat(bot.asks[0]["sections"][0])


def test_posting_a_card_is_retried_once_when_no_answer_comes_back():
    from belt.bot import BotError, HttpBot

    calls = []

    def flaky(request):
        calls.append(request.content)
        if len(calls) == 1:
            raise httpx.ReadTimeout("lost")
        return httpx.Response(201, json={"channel_id": "11", "message_id": "22"})

    bot = HttpBot("http://bot", "t", transport=httpx.MockTransport(flaky))
    assert bot.post_ask({"request_id": "r"})["message_id"] == "22"
    assert len(calls) == 2 and calls[0] == calls[1]  # identical, so the bot can recognise it

    def refuses(request):
        calls.append(request.content)
        return httpx.Response(422, text="computed content needs 2400 characters")

    calls.clear()
    with pytest.raises(BotError, match="422"):
        HttpBot("http://bot", "t", transport=httpx.MockTransport(refuses)).post_ask({})
    assert len(calls) == 1  # a refusal is not retried

    calls.clear()
    broke = httpx.MockTransport(lambda r: calls.append(1) or httpx.Response(500, text="discord"))
    with pytest.raises(BotError, match="500"):
        HttpBot("http://bot", "t", transport=broke).post_ask({})
    assert len(calls) == 1  # neither is an error the bot did answer with
