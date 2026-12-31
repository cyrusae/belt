"""Grants: a standing approval for small scratch work, and every way a plan can fail to fit."""

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from belt import api, approvals, clients, grants, runner, submit
from belt.app import app
from tests.hostile import SECRET, Hostile, provider_good
from tests.test_approvals import tap
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_runner import WORST, go, lot_of, world  # noqa: F401

HOUR = timedelta(hours=1)


def ask(conn, bot, ceiling="2", **kw):  # noqa: F811
    kw.setdefault("lasts", HOUR)
    kw.setdefault("funding_source", "openrouter_card")
    kw.setdefault("note", "probing prompt wording")
    kw.setdefault("client", "agent")
    return grants.request_grant(conn, bot, "trial", "scratch", ceiling, **kw)


def answer(conn, bot, action="approve"):  # noqa: F811
    card = bot.asks[-1]
    return approvals.handle_tap(
        conn, {**tap(card["request_id"], card["content_hash"], action),
               "tapped_at": datetime.now(UTC)})  # fmt: skip


def draft(conn, lot_ids, allocation="0.2", ceiling=None):  # noqa: F811
    lots = [{"lot_id": i, "allocation_usd": allocation, "delivery": {"timeout_s": 1}}
            for i in lot_ids]  # fmt: skip
    return approvals.create_plan(conn, "trial", lots,
                                 ceiling or str(float(allocation) * len(lot_ids)))  # fmt: skip


def test_a_granted_plan_starts_without_a_card_and_is_announced(conn, world):  # noqa: F811
    grant_id = ask(conn, world)
    card = world.asks[-1]
    assert card["title"] == "Grant 1: up to $2.00 of scratch work in trial"
    assert card["buttons"][0]["label"] == "Grant up to $2.00"
    lot_id = lot_of(conn, 1)
    plan_id = draft(conn, [lot_id])
    with pytest.raises(approvals.NotAllowed, match="the grant is pending"):
        grants.start_under(conn, world, plan_id, grant_id, "agent")  # asked is not granted

    facts = {f["label"]: f for f in card["sections"][0]["facts"]}
    assert facts["Good for"]["value"] == "60 minutes" and "approve" in facts["Good for"]["note"]
    assert grants.show(conn, grant_id)["expires_at"] is None  # no clock until the tap
    # Approved long after it was asked for: the hour starts now, not then.
    late = datetime.now(UTC) + timedelta(hours=20)
    granted = approvals.handle_tap(
        conn, {**tap(card["request_id"], card["content_hash"]), "tapped_at": late}, now=late)  # fmt: skip
    assert granted["status"] == "granted"
    conn.execute("UPDATE spend_grant SET expires_at = now() + interval '1 hour'")  # back to today
    conn.commit()
    asks = len(world.asks)
    grants.start_under(conn, world, plan_id, grant_id, "agent")
    assert len(world.asks) == asks  # no new question
    assert world.notices[-1]["title"] == f"Plan {plan_id} started under grant {grant_id}"
    via, note = conn.execute(
        "SELECT decided_via, note FROM approval_request WHERE plan_id = %s", (plan_id,)
    ).fetchone()
    assert (via, note) == ("grant", f"under grant {grant_id}")
    with Hostile("ok", good=provider_good) as server:
        assert go(server, lot_id)["ok"] == 1
    seen = grants.show(conn, grant_id)
    # The plan's only lot sealed, so the plan completed: the grant now holds what was
    # spent and not the plan's whole ceiling.
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "completed"
    assert seen["usable"] and seen["held_usd"] == "0.00002" and seen["plans"] == [plan_id]


def test_every_term_of_a_grant_is_checked(conn, world):  # noqa: F811
    grant_id = ask(conn, world, "1", per_lot_usd="0.3", per_lot_requests=3)
    answer(conn, world)

    def refused(plan_id, why, client="agent", **kw):
        with pytest.raises(approvals.NotAllowed, match=why):
            grants.start_under(conn, world, plan_id, grant_id, client, **kw)
        assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "draft"

    small = lot_of(conn, 2, order="small")
    refused(draft(conn, [small], "0.31"), "above the per-lot limit of \\$0.3")
    refused(draft(conn, [lot_of(conn, 4, order="many")]), "4 requests, above the per-lot limit")
    fits = draft(conn, [small])
    refused(fits, "the grant is for agent, and this is someone-else", client="someone-else")
    refused(fits, "the grant ran out", now=datetime.now(UTC) + 2 * HOUR)

    other = submit.draft_protocol(conn, "trial", "scratch-2")
    request_id = approvals.request_registration(conn, world, other, "scratch")
    approvals.handle_tap(conn, tap(request_id, world.asks[-1]["content_hash"]))
    elsewhere = submit.submit_lot(conn, "trial", "scratch-2", "x", {
        "api_provider": "openrouter", "model": "vendor/model"}, [
        {"item_key": "a", "messages": [{"role": "user", "content": "hi"}]}],
        {"max_tokens": 16})["lot_id"]  # fmt: skip
    refused(draft(conn, [small, elsewhere], ceiling="0.5"), "not under protocol scratch")

    # The ceiling counts what earlier plans hold: 0.2 + 0.2 + 0.2 + 0.2 + 0.2 fits $1, a
    # sixth does not.
    lots = [lot_of(conn, 1, order=f"l{i}") for i in range(6)]
    for lot_id in lots[:5]:
        grants.start_under(conn, world, draft(conn, [lot_id]), grant_id, "agent")
    refused(draft(conn, [lots[5]]), "does not fit: \\$1.0000 of the grant's \\$1.0000")
    # A plan that ends gives back what it did not spend.
    first = count(conn, "SELECT min(id) FROM plan WHERE grant_id = %s", grant_id)
    approvals.cancel_plan(conn, world, first, "done with it")
    grants.start_under(conn, world, draft(conn, [lots[5]]), grant_id, "agent")


def test_a_grant_can_be_denied_ignored_or_revoked(conn, world):  # noqa: F811
    lot_id = lot_of(conn, 1)
    denied = ask(conn, world)
    assert answer(conn, world, "deny")["status"] == "denied"
    with pytest.raises(approvals.NotAllowed, match="the grant is denied"):
        grants.start_under(conn, world, draft(conn, [lot_id]), denied, "agent")

    ignored = ask(conn, world, note="another try")
    approvals.expire_due(conn, world, now=datetime.now(UTC) + timedelta(hours=25))
    assert count(conn, "SELECT status FROM spend_grant WHERE id = %s", ignored) == "expired"
    assert answer(conn, world)["status"] == "expired"

    live = ask(conn, world, note="a third")
    card = world.asks[-1]
    assert [b["action"] for b in answer(conn, world)["buttons"]] == ["revoke"]
    plan_id = draft(conn, [lot_id])
    grants.start_under(conn, world, plan_id, live, "agent")
    revoked = approvals.handle_tap(conn, {
        **tap(card["request_id"], card["content_hash"], "revoke"), "tapped_at": datetime.now(UTC)})  # fmt: skip
    assert revoked["status"] == "revoked" and "1 plan(s)" in revoked["detail"]
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "cancelled"
    with Hostile("ok", good=provider_good) as server:
        with pytest.raises(approvals.NotAllowed, match="No approved plan"):
            go(server, lot_id)
        assert server.requests == []


@pytest.mark.parametrize(
    "change, why",
    [({"lasts": timedelta(minutes=1)}, "between five minutes and seven days"),
     ({"lasts": timedelta(days=30)}, "between five minutes and seven days"),
     ({"per_lot_usd": "5"}, "cannot be above"), ({"note": "  "}, "says what it is for"),
     ({"funding_source": ""}, "funding source"), ({"per_lot_requests": 0}, "at least 1"),
     ({"ceiling": "0"}, "at least"), ({"ceiling": "0.0005"}, "at least")],
)  # fmt: skip
def test_a_grant_that_makes_no_sense_is_not_asked_for(conn, world, change, why):  # noqa: F811
    asks = len(world.asks)
    with pytest.raises(approvals.NotAllowed, match=why):
        ask(conn, world, change.pop("ceiling", "2"), **change)
    assert len(world.asks) == asks and count(conn, "SELECT count(*) FROM spend_grant") == 0


def test_grants_are_only_for_scratch_protocols(conn, world):  # noqa: F811
    pilot = submit.draft_protocol(conn, "trial", "pilot-1")
    request_id = approvals.request_registration(conn, world, pilot, "pilot")
    approvals.handle_tap(conn, tap(request_id, world.asks[-1]["content_hash"]))
    with pytest.raises(approvals.NotAllowed, match="registered scratch protocols"):
        grants.request_grant(conn, world, "trial", "pilot-1", "2", lasts=HOUR,
                             funding_source="card", note="x", client="agent")  # fmt: skip


def test_an_agent_uses_a_grant_over_http_and_another_token_cannot(conn, world):  # noqa: F811
    with Hostile("ok", good=provider_good) as server:
        app.dependency_overrides[api.get_bot] = lambda: world
        app.dependency_overrides[api.get_run_settings] = lambda: runner.Settings(
            url=server.url, key=SECRET)  # fmt: skip
        try:
            http = TestClient(app)
            mine = {"Authorization": "Bearer " + clients.add(conn, "agent", True, "trial")}
            other = {"Authorization": "Bearer " + clients.add(conn, "other", True, "trial")}
            made = http.post("/grants", headers=mine, json={
                "project": "trial", "protocol": "scratch", "ceiling_usd": "2",
                "lasts_minutes": 60, "funding_source": "card", "note": "probing"})  # fmt: skip
            assert made.status_code == 202
            grant_id = made.json()["grant_id"]
            answer(conn, world)
            lot_id = lot_of(conn, 1)
            plan = http.post("/plans", headers=other, json={
                "project": "trial", "ceiling_usd": "0.2",
                "lots": [{"lot_id": lot_id, "delivery": {"timeout_s": 2}}]}).json()  # fmt: skip
            path = f"/plans/{plan['plan_id']}/request-approval?grant_id={grant_id}"
            stolen = http.post(path, headers=other)
            assert stolen.status_code == 409 and "the grant is for agent" in stolen.text
            started = http.post(path, headers=mine)
            assert started.status_code == 202 and started.json()["status"] == "approved"
            assert http.post(f"/lots/{lot_id}/run", headers=mine).status_code == 202
            seen = http.get(f"/grants/{grant_id}", headers=mine).json()
            assert seen["plans"] == [plan["plan_id"]] and seen["left_usd"] == "1.8000"
        finally:
            app.dependency_overrides.clear()


def test_worst_is_small_enough_for_these_tests():
    assert WORST < 1  # the allocations above are stated by hand


def test_pausing_everything_ends_grants_too(conn, world, monkeypatch, capsys):  # noqa: F811
    """A grant left alive would let a new plan start right after everything was paused."""
    from belt import stop

    i = conn.info
    monkeypatch.setenv(
        "BELT_DSN", f"postgresql://{i.user}:{i.password}@{i.host}:{i.port}/{i.dbname}"
    )
    for name in ("BELT_BOT_URL", "BELT_APPROVALS"):
        monkeypatch.delenv(name, raising=False)
    grant_id = ask(conn, world)
    answer(conn, world)
    running = draft(conn, [lot_of(conn, 1)])
    grants.start_under(conn, world, running, grant_id, "agent")
    assert stop.main(["status"]) == 0
    assert f"grant {grant_id} (trial): small plans may start" in capsys.readouterr().out

    assert stop.main(["pause-all", "stop"]) == 0
    assert f"Ended grant(s) {grant_id}." in capsys.readouterr().out
    conn.rollback()
    assert count(conn, "SELECT status FROM plan WHERE id = %s", running) == "paused"  # kept
    late = draft(conn, [lot_of(conn, 1, order="late")])
    with pytest.raises(approvals.NotAllowed, match="the grant is revoked"):
        grants.start_under(conn, world, late, grant_id, "agent")
    # Its card is told, and loses its Revoke button.
    owed = count(conn, "SELECT card_owed FROM approval_request WHERE grant_id = %s "
                       "AND kind = 'grant'", grant_id)  # fmt: skip
    assert owed["status"] == "revoked" and owed["buttons"] == []
    assert grants.live(conn) == []
