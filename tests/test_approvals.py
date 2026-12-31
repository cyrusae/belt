"""Approval pipeline tests with a stand-in for the bot. Need Postgres."""

import re
from datetime import UTC, datetime, timedelta

import pytest

from belt import approvals
from belt.bot import BotError
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_linkers import repo  # noqa: F401

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)


class FakeBot:
    def __init__(self, fail=False, too_long=False):
        self.asks, self.notices, self.statuses, self.threads, self.fail = [], [], [], [], fail
        self.too_long = too_long

    def preview_ask(self, ask):
        if self.too_long and not any(s.get("place") == "thread" for s in ask["sections"]):
            raise BotError("approval bot answered 422: computed content needs 2400 characters", 422)
        return {"body_chars": 100, "body_limit": 2000}

    def post_ask(self, ask):
        if self.fail:
            raise BotError("down")
        self.asks.append(ask)
        return {"channel_id": "c1", "message_id": f"m{len(self.asks)}", "thread_id": None}

    def post_notice(self, notice):
        self.notices.append(notice)
        return {"channel_id": "c1", "message_id": "n1"}

    def put_status(self, message_id, update):
        self.statuses.append((message_id, update))

    def post_thread(self, message_id, channel_id, sections):
        self.threads.append((message_id, sections))
        return {"thread_id": "t1"}


def flat(section) -> str:
    """A section's content as text, whichever of rtfc's shapes it uses."""

    def fact(f):
        return " ".join(str(f[k]) for k in ("label", "value", "note") if f.get(k))

    if "text" in section:
        return section["text"]
    if "facts" in section:
        return "\n".join(fact(f) for f in section["facts"])
    return "\n".join(
        r["title"] + ": " + " · ".join(fact(f) for f in r["facts"]) for r in section["rows"]
    )


def tap(request_id, digest, action="approve", user="42"):
    return {"caller": "belt", "request_id": request_id, "hash_prefix": digest[:12],
            "action": action, "user_id": user, "user_name": "cyrus", "tapped_at": NOW}  # fmt: skip


@pytest.fixture
def lots(conn, repo):  # noqa: F811
    return [r[0] for r in conn.execute("SELECT id FROM lot ORDER BY id")]


def plan(conn, lots, ceiling=5, note="smoke test", **kw):  # noqa: F811
    return approvals.create_plan(
        conn, "study", [{"lot_id": i, "allocation_usd": 1} for i in lots], ceiling, note=note, **kw
    )


def asked(conn, bot, plan_id):  # noqa: F811
    request_id = approvals.request_approval(conn, bot, plan_id, now=NOW)
    return request_id, bot.asks[-1]["content_hash"]


def test_plan_hash_covers_lots_allocations_and_ceiling():
    a = [{"lot_hash": "x", "allocation_usd": 1}, {"lot_hash": "y", "allocation_usd": 2}]
    assert approvals.plan_hash(a, 5) == approvals.plan_hash(list(reversed(a)), "5.0")
    assert approvals.plan_hash(a, 5) != approvals.plan_hash(a, 6)
    b = [{"lot_hash": "x", "allocation_usd": 1}, {"lot_hash": "y", "allocation_usd": 3}]
    assert approvals.plan_hash(a, 5) != approvals.plan_hash(b, 5)


def test_create_plan_refuses_what_cannot_be_approved(conn, lots):  # noqa: F811
    with pytest.raises(approvals.NotAllowed, match="more than the plan's ceiling"):
        plan(conn, lots, ceiling=1)
    with pytest.raises(approvals.NotAllowed, match="not in project"):
        approvals.create_plan(conn, "study", [{"lot_id": 10**9, "allocation_usd": 1}], 5)
    assert plan(conn, lots) == plan(conn, lots)  # the same content is the same plan


def test_nothing_may_start_until_a_tap_approves(conn, lots):  # noqa: F811
    bot = FakeBot()
    assert "not in any plan" in approvals.may_start(conn, lots[0])[1]
    plan_id = plan(conn, lots)
    request_id, digest = asked(conn, bot, plan_id)
    ok, why = approvals.may_start(conn, lots[0])
    assert not ok and "Only a person can approve" in why

    card = bot.asks[0]
    assert [b["action"] for b in card["buttons"]] == ["approve", "deny"]
    assert card["why"] == [{"provenance": "fresh", "text": "smoke test"}]
    assert all(s["provenance"] == "computed" for s in card["sections"])
    # Each section uses exactly one of rtfc's shapes, and belt sends no markup in them.
    assert all(sum(k in s for k in ("text", "facts", "rows")) == 1 for s in card["sections"])
    assert [s["title"] for s in card["sections"][:2]] == ["Plan", "Lots"]
    assert "facts" in card["sections"][0] and len(card["sections"][1]["rows"]) == len(lots)
    money = [f for f in card["sections"][0]["facts"] if f["role"] == "money"]
    assert money[0] == {"value": "$5.00", "role": "money", "label": "Ceiling",
                        "note": "allocations $4.00"}  # fmt: skip
    assert not re.search(r"[*`_]{2}|`", flat(card["sections"][0]))
    assert all(s.get("place", "card") == "card" for s in card["sections"])  # 4 lots fit

    out = approvals.handle_tap(conn, tap(request_id, digest), now=NOW)
    assert out["status"] == "approved" and out["tone"] == "good"
    assert [b["action"] for b in out["buttons"]] == ["pause_all"]
    assert approvals.may_start(conn, lots[0])[0]
    row = conn.execute(
        "SELECT status, approver, decided_via, amount_approved FROM approval_request"
    ).fetchone()
    assert row[:3] == ("approved", "42", "discord") and row[3] == 5


def test_stale_and_repeat_taps_change_nothing(conn, lots):  # noqa: F811
    bot = FakeBot()
    request_id, digest = asked(conn, bot, plan(conn, lots))
    assert approvals.handle_tap(conn, tap(request_id, "0" * 64), now=NOW)["status"] == "stale card"
    assert count(conn, "SELECT count(*) FROM approval_request WHERE status = 'pending'") == 1
    assert (
        approvals.handle_tap(conn, tap(request_id, digest, "deny"), now=NOW)["status"] == "denied"
    )
    again = approvals.handle_tap(conn, tap(request_id, digest, "approve"), now=NOW)
    assert again["status"] == "denied" and "Already denied" in again["detail"]
    assert not approvals.may_start(conn, lots[0])[0]
    assert approvals.handle_tap(conn, tap("nope", digest), now=NOW)["status"] == "unknown request"
    results = [r[0] for r in conn.execute("SELECT result FROM approval_tap ORDER BY id")]
    assert results == ["stale", "applied", "repeat", "unknown"]


def test_unanswered_means_no(conn, lots):  # noqa: F811
    bot = FakeBot()
    request_id, digest = asked(conn, bot, plan(conn, lots))
    late = NOW + timedelta(days=2)
    assert approvals.handle_tap(conn, tap(request_id, digest), now=late)["status"] == "expired"
    assert not approvals.may_start(conn, lots[0])[0]

    asked(conn, bot, plan(conn, lots, ceiling=6))
    assert approvals.expire_due(conn, bot, now=late) == 1
    assert bot.statuses[-1][1]["status"] == "expired"


def test_pause_all_and_resume(conn, lots):  # noqa: F811
    bot = FakeBot()
    request_id, digest = asked(conn, bot, plan(conn, lots))
    approvals.handle_tap(conn, tap(request_id, digest), now=NOW)
    out = approvals.handle_tap(conn, tap(request_id, digest, "pause_all"), now=NOW)
    assert out["status"] == "paused" and [b["action"] for b in out["buttons"]] == ["resume"]
    assert "paused" in approvals.may_start(conn, lots[0])[1]
    approvals.handle_tap(conn, tap(request_id, digest, "resume"), now=NOW)
    assert approvals.may_start(conn, lots[0])[0]


def test_an_edit_is_a_superseding_plan_with_a_diff(conn, lots):  # noqa: F811
    bot = FakeBot()
    first = plan(conn, lots)
    request_id, digest = asked(conn, bot, first)
    approvals.handle_tap(conn, tap(request_id, digest), now=NOW)

    second = plan(conn, lots[:-1], ceiling=8, supersedes=first)
    new_request, new_digest = asked(conn, bot, second)
    titles = [s["title"] for s in bot.asks[-1]["sections"]]
    assert f"Changes since plan {first}" in titles and "Earlier decisions" in titles
    changes = next(flat(s) for s in bot.asks[-1]["sections"] if s["title"].startswith("Changes"))
    assert "ceiling $5.00 -> $8.00" in changes and "removed:" in changes
    # The old approval no longer counts, and its card says so.
    assert conn.execute("SELECT status, superseded_by FROM approval_request WHERE id = %s",
                        (request_id,)).fetchone() == ("superseded", new_request)  # fmt: skip
    assert bot.statuses[-1][1]["status"] == "superseded"
    assert not approvals.may_start(conn, lots[0])[0]
    assert approvals.handle_tap(conn, tap(request_id, digest), now=NOW)["status"] == "superseded"
    approvals.handle_tap(conn, tap(new_request, new_digest), now=NOW)
    assert approvals.may_start(conn, lots[0])[0]
    assert not approvals.may_start(conn, lots[-1])[0]  # dropped from the new plan


def test_allocation_is_a_limit_inside_the_ceiling(conn, lots):  # noqa: F811
    bot = FakeBot()
    plan_id = plan(conn, lots)
    request_id, digest = asked(conn, bot, plan_id)
    approvals.handle_tap(conn, tap(request_id, digest), now=NOW)
    assert approvals.may_start(conn, lots[0], next_cost_usd=0.5)[0]
    ok, why = approvals.may_start(conn, lots[0], next_cost_usd=1.5)
    assert not ok and "budget checkpoint" in why


def test_an_unposted_request_does_not_linger(conn, lots):  # noqa: F811
    plan_id = plan(conn, lots)
    with pytest.raises(BotError):
        approvals.request_approval(conn, FakeBot(fail=True), plan_id, now=NOW)
    assert (
        conn.execute("SELECT status FROM plan WHERE id = %s", (plan_id,)).fetchone()[0] == "draft"
    )
    assert count(conn, "SELECT count(*) FROM approval_request WHERE status = 'pending'") == 0


def test_a_plan_with_no_why_is_refused(conn, lots):  # noqa: F811
    with pytest.raises(approvals.NotAllowed, match="Every ask carries a why"):
        approvals.request_approval(conn, FakeBot(), plan(conn, lots, note=None), now=NOW)


def test_cancel_is_loud(conn, lots):  # noqa: F811
    bot = FakeBot()
    plan_id = plan(conn, lots)
    request_id, digest = asked(conn, bot, plan_id)
    approvals.handle_tap(conn, tap(request_id, digest), now=NOW)
    approvals.cancel_plan(conn, bot, plan_id, "wrong prompt file", {"agent": "claude"})
    assert bot.notices[0]["title"] == f"Plan {plan_id} cancelled"
    assert bot.notices[0]["why"][0]["text"] == "wrong prompt file"
    assert bot.notices[0]["reply_to"] == "m1"  # under the plan's own card
    assert not approvals.may_start(conn, lots[0])[0]


def test_registration_needs_a_tap(conn, lots):  # noqa: F811
    bot = FakeBot()
    protocol_id = conn.execute(
        "INSERT INTO protocol (project_id, slug, label, spec) SELECT id, 'pilot-1', 'imported', "
        "'{\"recovery\": []}' FROM project WHERE slug = 'study' RETURNING id"
    ).fetchone()[0]
    conn.commit()
    request_id = approvals.request_registration(conn, bot, protocol_id, "pilot", now=NOW)
    digest = bot.asks[0]["content_hash"]
    assert "Recovery clauses 0 no patches" in flat(bot.asks[0]["sections"][0])
    assert conn.execute("SELECT registered_at FROM protocol WHERE id = %s",
                        (protocol_id,)).fetchone()[0] is None  # fmt: skip
    with pytest.raises(approvals.NotAllowed, match="already has a registration request"):
        approvals.request_registration(conn, bot, protocol_id, "main", now=NOW)
    assert approvals.handle_tap(conn, tap(request_id, digest), now=NOW)["buttons"] == []
    label, registered = conn.execute(
        "SELECT label, registered_at FROM protocol WHERE id = %s", (protocol_id,)
    ).fetchone()
    assert label == "pilot" and registered is not None
    with pytest.raises(approvals.NotAllowed, match="does not change"):
        approvals.request_registration(conn, bot, protocol_id, "main", now=NOW)


def test_shared_name_keeps_only_what_tells_lots_apart():
    names = ["exp1-gen-opus-low-gpv-ftm", "exp1-gen-haiku-max-gpv-ftm"]
    assert approvals.shared_name(names) == ("exp1-gen-", "-gpv-ftm")
    assert approvals.shared_name(["alpha", "beta"]) == ("", "")
    assert approvals.shared_name(["only-one"]) == ("", "")


def test_a_long_plan_gets_a_summary_card_and_every_lot_in_the_thread(conn, lots, monkeypatch):  # noqa: F811
    monkeypatch.setattr(approvals, "CARD_LOT_LINES", 3)
    bot = FakeBot()
    asked(conn, bot, plan(conn, lots))
    sections = bot.asks[0]["sections"]
    summary = next(s for s in sections if s["title"].startswith(f"{len(lots)} lots across"))
    assert summary["title"] == f"{len(lots)} lots across 3 models (each listed in the thread)"
    assert "lab/coder: 2 lots · $2.00" in flat(summary)
    threaded = [s for s in sections if s.get("place") == "thread"]
    assert sum(len(s["rows"]) for s in threaded) == len(lots)
    assert " items" not in flat(summary)  # never split between card and thread


def test_a_card_the_bot_says_is_too_long_falls_back_to_the_summary(conn, lots):  # noqa: F811
    bot = FakeBot(too_long=True)
    asked(conn, bot, plan(conn, lots))
    sections = bot.asks[0]["sections"]
    assert sum(len(s["rows"]) for s in sections if s.get("place") == "thread") == len(lots)
    assert any(s["title"].endswith("(each listed in the thread)") for s in sections)


def test_budgets_round_up_and_spent_money_never_reads_as_nothing():
    assert approvals._money("0.0002") == "$0.01" and approvals._money("1.001") == "$1.01"
    assert approvals._money(0) == "$0.00" and approvals._money("0.01") == "$0.01"
    assert approvals._spent("0.00005") == "under $0.01" and approvals._spent(0) == "$0.00"
    assert approvals._spent("0.014") == "$0.01" and approvals._spent("1234.565") == "$1,234.57"


def test_a_budget_under_a_cent_reads_as_a_cent_or_under(conn, lots):  # noqa: F811
    assert approvals._budget("0.0002") == "$0.01 or under" and approvals._budget("0.01") == "$0.01"
    assert approvals._budget("3.501") == "$3.51" and approvals._budget(0) == "$0.00"
    bot = FakeBot()
    plan_id = approvals.create_plan(
        conn, "study", [{"lot_id": i, "allocation_usd": "0.0002"} for i in lots], "0.01", note="x"
    )
    approvals.request_approval(conn, bot, plan_id, now=NOW)
    head, rows = bot.asks[-1]["sections"][0], bot.asks[-1]["sections"][1]
    # Each lot's cent is a ceiling on its figure, so the rows need not add up to the total.
    # Each row is titled with its lot's own name (what is left once the shared part is cut).
    names = [r[0] for r in conn.execute(
        'SELECT o.slug FROM lot l JOIN "order" o ON o.id = l.order_id WHERE l.id = ANY(%s)',
        (lots,))]  # fmt: skip
    prefix, suffix = approvals.shared_name(names)
    expected = sorted(n[len(prefix) : len(n) - len(suffix)] or n for n in names)
    assert sorted(r["title"] for r in rows["rows"]) == expected
    assert not {r["title"] for r in rows["rows"]} & set(approvals.DELIVERY)
    money = [f for row in rows["rows"] for f in row["facts"] if f["role"] == "money"]
    assert len(money) == len(lots) > 1
    assert all((f["value"], f["note"]) == ("$0.01", "or under") for f in money)
    ceiling = next(f for f in head["facts"] if f.get("label") == "Ceiling")
    assert ceiling["value"] == "$0.01" and ceiling["note"] == "allocations $0.01 or under"
    # A whole-cent amount gets no rider.
    whole = approvals.create_plan(
        conn, "study", [{"lot_id": i, "allocation_usd": "0.25"} for i in lots], "5", note="y"
    )
    approvals.request_approval(conn, bot, whole, now=NOW)
    money = [f for row in bot.asks[-1]["sections"][1]["rows"] for f in row["facts"]
             if f["role"] == "money"]  # fmt: skip
    assert all(f["value"] == "$0.25" and "note" not in f for f in money)


def test_what_lapsed_or_was_denied_can_be_asked_for_again(conn, lots):  # noqa: F811
    """It once led in a circle: the same content gave back the plan that was over."""
    bot = FakeBot()
    first = plan(conn, lots)
    asked(conn, bot, first)
    assert plan(conn, lots) == first  # still waiting: the same plan
    approvals.expire_due(conn, bot, NOW + timedelta(days=2))
    second = plan(conn, lots)
    assert second != first
    request_id, digest = asked(conn, bot, second)
    approvals.handle_tap(conn, tap(request_id, digest, "deny"), now=NOW)
    third = plan(conn, lots)
    request_id, digest = asked(conn, bot, third)
    assert "denied earlier" in str(bot.asks[-1]["sections"])  # and the person is told so
    approvals.handle_tap(conn, tap(request_id, digest), now=NOW)
    assert plan(conn, lots) == third and approvals.may_start(conn, lots[0])[0]
    assert [r[0] for r in conn.execute("SELECT status FROM plan ORDER BY id")] == [
        "expired", "denied", "approved"]  # fmt: skip
