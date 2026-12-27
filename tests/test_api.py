"""The agent-facing API, against a real database and a stand-in bot."""

import pytest
from fastapi.testclient import TestClient

from belt import api, clients
from belt.app import app
from tests.test_approvals import NOW, FakeBot, lots, tap  # noqa: F401
from tests.test_import_harness import conn  # noqa: F401
from tests.test_linkers import repo  # noqa: F401


@pytest.fixture
def http(conn, lots, monkeypatch):  # noqa: F811
    info = conn.info
    monkeypatch.setenv(
        "BELT_DSN",
        f"postgresql://{info.user}:{info.password}@{info.host}:{info.port}/{info.dbname}",
    )
    monkeypatch.setenv("BELT_TAP_TOKEN", "from-the-bot")
    bot = FakeBot()
    app.dependency_overrides[api.get_bot] = lambda: bot
    client = TestClient(app)
    client.bot = bot
    client.write = {"Authorization": "Bearer " + clients.add(conn, "agent", True)}
    client.read = {"Authorization": "Bearer " + clients.add(conn, "viewer", False)}
    yield client
    app.dependency_overrides.clear()


def new_plan(lots):  # noqa: F811
    return {"project": "study", "ceiling_usd": "5", "note": "smoke test", "model": "some-model",
            "lots": [{"lot_id": i, "allocation_usd": "1"} for i in lots]}  # fmt: skip


def test_there_is_no_way_to_approve_over_http():
    paths = {(m, r.path) for r in app.routes for m in getattr(r, "methods", ())}
    assert not [p for p in paths if "approve" in p[1].lower() or "grant" in p[1].lower()]
    # The only route that can change an approval's status is the bot's tap delivery.
    assert ("POST", "/approvals/taps") in paths


def test_an_agent_can_plan_ask_and_wait_but_only_a_tap_approves(http, lots):  # noqa: F811
    assert http.post("/plans", json=new_plan(lots)).status_code == 401
    assert http.post("/plans", json=new_plan(lots), headers=http.read).status_code == 403
    made = http.post("/plans", json=new_plan(lots), headers=http.write)
    assert made.status_code == 201 and made.json()["status"] == "draft"
    plan_id = made.json()["plan_id"]

    asked = http.post(f"/plans/{plan_id}/request-approval", headers=http.write)
    assert asked.status_code == 202 and asked.json()["status"] == "pending"
    card = http.bot.asks[0]
    assert {"label": "token", "value": "agent", "trust": "verified"} in card["requester"]
    assert {"label": "model", "value": "some-model", "trust": "claimed"} in card["requester"]
    again = http.post(f"/plans/{plan_id}/request-approval", headers=http.write)
    assert again.status_code == 409 and "supersedes" in again.json()["detail"]

    lot = lots[0]
    assert http.get(f"/lots/{lot}/may-start", headers=http.read).json()["may_start"] is False
    # An agent's token is not the bot's token.
    body = {**tap(asked.json()["request_id"], card["content_hash"]), "tapped_at": NOW.isoformat()}
    assert http.post("/approvals/taps", json=body, headers=http.write).status_code == 401
    assert http.get(f"/lots/{lot}/may-start", headers=http.read).json()["may_start"] is False

    done = http.post("/approvals/taps", json=body, headers={"Authorization": "Bearer from-the-bot"})
    assert done.status_code == 200 and done.json()["status"] == "approved"
    assert http.get(f"/lots/{lot}/may-start", headers=http.read).json()["may_start"] is True
    seen = http.get(f"/plans/{plan_id}", headers=http.read).json()
    assert seen["status"] == "approved" and seen["requests"][0]["status"] == "approved"
    assert [a["status"] for a in http.get("/approvals", headers=http.read).json()] == ["approved"]

    stopped = http.post(f"/plans/{plan_id}/cancel", json={"reason": "typo"}, headers=http.write)
    assert stopped.json()["status"] == "cancelled" and http.bot.notices
    assert http.get(f"/lots/{lot}/may-start", headers=http.read).json()["may_start"] is False


def test_refusals_say_what_to_do(http, lots):  # noqa: F811
    body = {**new_plan(lots), "ceiling_usd": "1"}
    refused = http.post("/plans", json=body, headers=http.write)
    assert refused.status_code == 422 and "Raise the ceiling" in refused.json()["detail"]


def test_a_token_scoped_to_one_project_stays_there(http, conn, lots):  # noqa: F811
    conn.execute("INSERT INTO project (slug) VALUES ('other')")
    conn.commit()
    scoped = {"Authorization": "Bearer " + clients.add(conn, "elsewhere", True, "other")}
    assert http.post("/plans", json=new_plan(lots), headers=scoped).status_code == 403
    clients.revoke(conn, "agent")
    assert http.post("/plans", json=new_plan(lots), headers=http.write).status_code == 401


def test_the_expiry_pass_closes_unanswered_requests(http, conn, lots, monkeypatch):  # noqa: F811
    from belt import app as app_module

    made = http.post("/plans", json=new_plan(lots), headers=http.write).json()
    http.post(f"/plans/{made['plan_id']}/request-approval", headers=http.write)
    monkeypatch.setattr(api, "get_bot", lambda: http.bot)
    assert app_module.expire_once() == 0
    conn.execute("UPDATE approval_request SET expires_at = now() - interval '1 minute'")
    conn.commit()
    assert app_module.expire_once() == 1
    assert http.get(f"/plans/{made['plan_id']}", headers=http.read).json()["status"] == "expired"
    assert http.bot.statuses[-1][1]["status"] == "expired"
