"""When the approval bot is down. The rule: starting needs it, stopping never does, and
what belt owes the channel is delivered when the bot returns."""

from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from fastapi.testclient import TestClient

from belt import api, approvals, clients, outbox, runner, stop
from belt.app import app
from belt.bot import BotError
from tests.hostile import Hostile, provider_good
from tests.test_approvals import FakeBot, flat, tap
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_runner import approve, go, lot_of, pause_tap, world  # noqa: F401


class Bot(FakeBot):
    """A stand-in that can be switched off: every call then fails, as if unreachable."""

    down = False

    def _check(self):
        if self.down:
            raise BotError("approval bot unreachable: ConnectError")

    def post_ask(self, ask):
        self._check()
        return super().post_ask(ask)

    def post_notice(self, notice):
        self._check()
        return super().post_notice(notice)

    def put_status(self, message_id, update):
        self._check()
        return super().put_status(message_id, update)


@pytest.fixture
def bot(world):  # noqa: F811
    world.__class__ = Bot  # the same stand-in the fixtures already asked through
    return world


def dsn(conn):  # noqa: F811
    i = conn.info
    return f"postgresql://{i.user}:{i.password}@{i.host}:{i.port}/{i.dbname}"


def test_starting_needs_the_bot(conn, bot):  # noqa: F811
    lot_id = lot_of(conn, 2)
    plan_id = approvals.create_plan(conn, "trial", [{"lot_id": lot_id, "allocation_usd": 1}], 5)
    bot.down = True
    with pytest.raises(BotError):
        approvals.request_approval(conn, bot, plan_id)
    # Not queued: the plan is a draft again and nothing is owed.
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "draft"
    assert outbox.waiting(conn) == 0


def test_cancelling_during_an_outage_stops_a_run_that_is_under_way(conn, bot):  # noqa: F811
    lot_id = lot_of(conn, 6)
    plan_id = approve(conn, bot, [lot_id], concurrency=1)
    bot.down = True

    def cancel_on_the_second(path, n):
        if n == 1:
            with psycopg.connect(dsn(conn)) as other:
                left = approvals.cancel_plan(other, bot, plan_id, "stop, the prompt is wrong")
                assert left["runs_sending"] == 1  # this run, finishing what it had sent
        return "ok"

    with Hostile(cancel_on_the_second, good=provider_good) as server:
        done = go(server, lot_id, bot)
        assert len(server.requests) == 2  # the one in flight finished; nothing after it
        with pytest.raises(approvals.NotAllowed, match="No approved plan"):
            go(server, lot_id, bot)
    assert (done["state"], done["not_sent"]) == ("plan_cancelled", 4)
    assert bot.notices == [] and outbox.waiting(conn) == 2  # the footer and the notice


def test_the_late_notice_arrives_once_with_when_it_really_happened(conn, bot):  # noqa: F811
    lot_id = lot_of(conn, 2)
    plan_id = approve(conn, bot, [lot_id])
    bot.down = True
    approvals.cancel_plan(conn, bot, plan_id, "changed my mind")
    happened = count(conn, "SELECT happened_at FROM owed_notice")
    assert approvals.deliver_owed(conn, bot)["failed"]  # still down: still owed
    assert outbox.waiting(conn) == 2

    bot.down = False
    later = datetime.now(UTC) + timedelta(hours=3)
    done = approvals.deliver_owed(conn, bot, later)
    assert (done["statuses"], done["notices"], done["failed"]) == (1, 1, None)
    notice = bot.notices[-1]
    assert notice["title"] == f"Plan {plan_id} cancelled"
    late = notice["sections"][-1]
    assert late["title"] == "Delivered late" and f"{happened:%H:%M} UTC" in late["text"]
    assert bot.statuses[-1][1]["status"] == "cancelled"

    before = len(bot.notices), len(bot.statuses)
    approvals.deliver_owed(conn, bot, later)
    assert (len(bot.notices), len(bot.statuses)) == before and outbox.waiting(conn) == 0


def test_a_notice_delivered_promptly_says_nothing_about_lateness(conn, bot):  # noqa: F811
    lot_id = lot_of(conn, 1)
    plan_id = approve(conn, bot, [lot_id])
    approvals.cancel_plan(conn, bot, plan_id, "done")
    assert [s["title"] for s in bot.notices[-1]["sections"]] == ["Effect"]


def test_a_pause_question_from_an_outage_is_posted_without_any_agent(conn, bot):  # noqa: F811
    lot_id = lot_of(conn, 3)
    approve(conn, bot, [lot_id], concurrency=1, pause_after=1, retries=0)
    bot.down = True
    asks = len(bot.asks)
    with Hostile("error_500_html", good=provider_good) as server:
        assert go(server, lot_id, bot)["state"] == "paused_failures"
    assert len(bot.asks) == asks and outbox.waiting(conn) == 1
    assert count(conn, "SELECT status FROM approval_request WHERE kind = 'pause'") == "pending"

    bot.down = False
    done = approvals.deliver_owed(conn, bot)  # what the service does each minute
    assert done["questions"] == 1 and bot.asks[-1]["title"] == "Lot paused: ratings"
    assert pause_tap(conn, bot, "resume")["status"] == "resumed"


def test_a_question_overtaken_during_the_outage_is_never_posted(conn, bot):  # noqa: F811
    lot_id = lot_of(conn, 3)
    plan_id = approve(conn, bot, [lot_id], concurrency=1, pause_after=1, retries=0)
    bot.down = True
    asks = len(bot.asks)
    with Hostile("error_500_html", good=provider_good) as server:
        go(server, lot_id, bot)
    approvals.cancel_plan(conn, bot, plan_id, "never mind")  # overtakes the question
    bot.down = False
    done = approvals.deliver_owed(conn, bot)
    assert done["questions"] == 0 and len(bot.asks) == asks
    assert count(conn, "SELECT status FROM approval_request WHERE kind = 'pause'") == "cancelled"
    assert bot.notices[-1]["title"] == f"Plan {plan_id} cancelled"  # this one always goes


def test_a_question_that_stopped_applying_is_dropped_not_posted(conn, bot):  # noqa: F811
    lot_id = lot_of(conn, 3)
    approve(conn, bot, [lot_id], concurrency=1, pause_after=1, retries=0)
    bot.down = True
    asks = len(bot.asks)
    with Hostile("error_500_html", good=provider_good) as server:
        go(server, lot_id, bot)
    conn.execute("UPDATE plan_lot SET state = 'halted' WHERE lot_id = %s", (lot_id,))
    conn.commit()
    bot.down = False
    done = approvals.deliver_owed(conn, bot)
    assert (done["questions"], done["dropped"]) == (0, 1) and len(bot.asks) == asks
    assert outbox.waiting(conn) == 0


def test_only_the_newest_footer_for_a_card_is_sent(conn, bot):  # noqa: F811
    lot_id = lot_of(conn, 1)
    approve(conn, bot, [lot_id])
    request_id = bot.asks[-1]["request_id"]
    bot.down = True
    outbox.owe_status(conn, request_id, "paused", "warn", "first")
    outbox.owe_status(conn, request_id, "cancelled", "neutral", "second")
    conn.commit()
    bot.down = False
    sent = len(bot.statuses)
    approvals.deliver_owed(conn, bot)
    assert len(bot.statuses) == sent + 1 and bot.statuses[-1][1]["detail"] == "second"


def test_a_restart_loses_nothing_owed_and_resumes_nothing_stopped(conn, bot):  # noqa: F811
    lot_id, busy = lot_of(conn, 3), lot_of(conn, 2, order="busy")
    plan_id = approve(conn, bot, [lot_id, busy])
    bot.down = True
    approvals.cancel_plan(conn, bot, plan_id, "stop")
    # belt dies here, in the middle of two runs: both are still marked as sending.
    conn.execute(
        "INSERT INTO run (lot_id, plan_id, state, reserved_usd) VALUES (%s, %s, 'running', 0.5), "
        "(%s, %s, 'running', 0.25)",
        (lot_id, plan_id, busy, plan_id),
    )
    conn.commit()
    with psycopg.connect(dsn(conn)) as live, psycopg.connect(dsn(conn)) as restarted:
        # One of them really is still alive (another copy of belt holds its lot's lock).
        live.execute("SELECT pg_advisory_lock(%s, %s)", (runner.LOCK_SPACE, busy))
        assert runner.sweep_dead(restarted) == 1
        assert restarted.execute(
            "SELECT lot_id, state, reserved_usd FROM run ORDER BY id").fetchall() == [
            (lot_id, "interrupted", 0.5), (busy, "running", 0.25)]  # fmt: skip
        assert outbox.waiting(restarted) == 2  # what was owed is still owed
        bot.down = False
        approvals.deliver_owed(restarted, bot)
        assert bot.notices[-1]["title"] == f"Plan {plan_id} cancelled"
    with Hostile("ok", good=provider_good) as server:
        with pytest.raises(approvals.NotAllowed):
            go(server, lot_id, bot)
        assert server.requests == []


def test_an_agent_can_cancel_with_no_bot_at_all(conn, bot, monkeypatch):  # noqa: F811
    lot_id = lot_of(conn, 2)
    plan_id = approve(conn, bot, [lot_id])
    conn.execute(
        "INSERT INTO run (lot_id, plan_id, state, reserved_usd, mode) "
        "VALUES (%s, %s, 'submitted', 0.37, 'batch')",
        (lot_id, plan_id),
    )
    conn.commit()
    monkeypatch.setenv("BELT_DSN", dsn(conn))
    monkeypatch.delenv("BELT_BOT_URL", raising=False)
    monkeypatch.setattr(api, "TELL_WAIT_S", 0.5)
    http = TestClient(app)
    http.headers["Authorization"] = "Bearer " + clients.add(conn, "agent", True, "trial")
    answered = http.post(f"/plans/{plan_id}/cancel", json={"reason": "wrong model"})
    assert answered.status_code == 200, answered.text
    body = answered.json()
    assert body["outstanding"] == {"runs_sending": 0, "batches_at_the_provider": 1,
                                   "worst_case_still_to_come_usd": "0.370000"}  # fmt: skip
    assert "could not be told yet" in body["note"]
    conn.rollback()
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "cancelled"
    notice = count(conn, "SELECT body FROM owed_notice")
    assert "1 batch(es) at the provider, at most $0.37 more" in notice["sections"][0]["text"]


def test_the_owner_can_stop_everything_from_the_command_line(conn, bot, monkeypatch, capsys):  # noqa: F811
    a, b = lot_of(conn, 2, order="a"), lot_of(conn, 2, order="b")
    first, second = approve(conn, bot, [a]), approve(conn, bot, [b], ceiling=6)
    monkeypatch.setenv("BELT_DSN", dsn(conn))
    monkeypatch.delenv("BELT_BOT_URL", raising=False)  # no bot: stopping must still work

    assert stop.main(["status"]) == 0
    assert f"plan {first} (trial): approved" in capsys.readouterr().out

    assert stop.main(["pause-all", "the laptop is on fire"]) == 0
    said = capsys.readouterr().out
    assert f"Paused plan(s) {first}, {second}" in said and "could not be told yet" in said
    conn.rollback()
    with (
        Hostile("ok", good=provider_good) as server,
        pytest.raises(approvals.NotAllowed, match="Resume button"),
    ):
        go(server, a, bot)
    # Resuming is starting, so it takes a tap; the card is owed a Resume button for it.
    owed = conn.execute(
        "SELECT card_owed FROM approval_request WHERE plan_id = %s", (first,)).fetchone()[0]  # fmt: skip
    assert owed["status"] == "paused" and [x["action"] for x in owed["buttons"]] == ["resume"]
    approvals.deliver_owed(conn, bot)
    card = bot.asks[-2]  # the first plan's card
    resumed = approvals.handle_tap(conn, tap(card["request_id"], card["content_hash"], "resume"))
    assert resumed["status"] == "approved"

    assert stop.main(["cancel", str(second), "not needed"]) == 0
    assert f"Plan {second} is cancelled" in capsys.readouterr().out
    assert stop.main(["cancel", str(second), "again"]) == 1
    conn.rollback()
    assert count(conn, "SELECT status FROM plan WHERE id = %s", second) == "cancelled"
    assert "the owner, from the command line" in flat(
        {
            "text": str(
                conn.execute("SELECT body FROM owed_notice ORDER BY id DESC LIMIT 1").fetchone()[0]
            )
        }
    )


def test_a_reply_to_a_card_the_bot_does_not_know_is_posted_on_its_own():
    import httpx2 as httpx

    from belt.bot import HttpBot

    seen = []

    def answer(request):
        body = __import__("json").loads(request.content)
        seen.append(body)
        if "reply_to" in body:
            return httpx.Response(
                404, json={"detail": "reply_to is not one of this caller's cards here"}
            )
        return httpx.Response(201, json={"channel_id": "11", "message_id": "22"})

    client = HttpBot("http://bot", "t", transport=httpx.MockTransport(answer))
    assert client.post_notice({"title": "x", "reply_to": "999"})["message_id"] == "22"
    assert [("reply_to" in b) for b in seen] == [True, False]
    assert client.post_ask({"title": "y", "reply_to": "999"})["message_id"] == "22"
    # Any other 404 is not papered over.
    gone = httpx.MockTransport(lambda r: httpx.Response(404, json={"detail": "Not Found"}))
    with pytest.raises(BotError, match="404"):
        HttpBot("http://bot", "t", transport=gone).post_notice({"title": "x", "reply_to": "9"})


def test_a_message_the_bot_refuses_outright_does_not_hold_up_the_rest(conn, bot):  # noqa: F811
    a, b = lot_of(conn, 1, order="a"), lot_of(conn, 1, order="b")
    first, second = approve(conn, bot, [a]), approve(conn, bot, [b], ceiling=6)
    bot.down = True
    approvals.cancel_plan(conn, bot, first, "one")
    approvals.cancel_plan(conn, bot, second, "two")
    bot.down = False

    def choosy(notice):  # the bot is up, and refuses the first notice for good
        if f"Plan {first} " in notice["title"]:
            raise BotError("approval bot answered 422: no", 422)
        return FakeBot.post_notice(bot, notice)

    bot.post_notice = choosy
    done = approvals.deliver_owed(conn, bot)
    assert (done["notices"], done["refused"], done["failed"]) == (1, 1, None)
    assert bot.notices[-1]["title"] == f"Plan {second} cancelled"  # not stuck behind it
    assert outbox.waiting(conn) == 0  # nothing left to retry, so nothing to alert about
    reason = count(conn, "SELECT last_error FROM owed_notice WHERE refused_at IS NOT NULL")
    assert "422" in reason
    # An outage, or the bot not recognising belt, is not a refusal of the message: keep it.
    third = approve(conn, bot, [lot_of(conn, 1, order="c")], ceiling=7)
    for status in (None, 401, 429, 500, 503):

        def unwell(notice, status=status):
            raise BotError("approval bot unwell", status)

        bot.post_notice = unwell
        if status is None:
            approvals.cancel_plan(conn, bot, third, "three")
        else:
            approvals.deliver_owed(conn, bot)
        assert outbox.waiting(conn) >= 1, status
