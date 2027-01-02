"""belt on one machine: the owner's page, the tools over HTTP, and the study folder."""

import asyncio
import csv
import json
import os
import re
from datetime import UTC, datetime, timedelta

import httpx2 as httpx
import pytest
from starlette.testclient import TestClient

from belt import api, approvals, approve, clients, local, runner, study, submit
from belt.app import app as cluster_app
from tests.hostile import SECRET, Hostile, provider_good
from tests.test_import_harness import conn  # noqa: F401
from tests.test_runner import PARAMS, SETUP, go, items, lot_of, world  # noqa: F401

WORDS = "correct horse battery"


@pytest.fixture
def here(conn, world, monkeypatch, tmp_path):  # noqa: F811
    i = conn.info
    monkeypatch.setenv(
        "BELT_DSN", f"postgresql://{i.user}:{i.password}@{i.host}:{i.port}/{i.dbname}"
    )
    monkeypatch.setenv("BELT_APPROVALS", "page")
    monkeypatch.setenv("BELT_PANEL", "on")
    monkeypatch.setenv("BELT_PANEL_HOST", "localhost")
    monkeypatch.setenv("BELT_STUDY_DIR", str(tmp_path))
    monkeypatch.delenv("BELT_BOT_URL", raising=False)
    approve.set_owner(conn, "AJ", WORDS)
    with TestClient(local.app, base_url="http://localhost:8642") as client:
        client.folder = tmp_path
        client.agent = {"Authorization": "Bearer " + clients.add(conn, "agent", True, "trial")}
        yield client
    cluster_app.dependency_overrides.clear()


def card(page, holding: str) -> str:
    """The one card on the page that holds this text."""
    found = [c for c in page.get("/approve").text.split("<div class=card>")[1:] if holding in c]
    assert len(found) == 1, (holding, len(found))
    return found[0]


def press(page, holding: str, action: str, passphrase: str = WORDS, **headers):
    html = card(page, holding)
    assert f"value='{action}'" in html
    fields = dict(re.findall(r"<input type=hidden name=(\w+) value='([^']*)'>", html))
    return page.post("/approve", data={**fields, "action": action, "passphrase": passphrase},
                     headers=headers)  # fmt: skip


def a_plan(page, conn, n=3, note="why not", **delivery):  # noqa: F811
    lot = lot_of(conn, n)
    made = page.post("/plans", headers=page.agent, json={
        "project": "trial", "ceiling_usd": "1", "note": note,
        "lots": [{"lot_id": lot, "delivery": {"timeout_s": 2, **delivery}}]})  # fmt: skip
    assert made.status_code == 201, made.text
    plan_id = made.json()["plan_id"]
    asked = page.post(f"/plans/{plan_id}/request-approval", headers=page.agent)
    assert asked.status_code == 202, asked.text
    return plan_id, lot


def status(conn, plan_id):  # noqa: F811
    conn.rollback()
    return conn.execute("SELECT status FROM plan WHERE id = %s", (plan_id,)).fetchone()[0]


# ---- who may approve -----------------------------------------------------------------------


def test_the_service_a_cluster_runs_has_no_approval_page_and_no_tools_door():
    client = TestClient(cluster_app)
    assert client.get("/approve").status_code == 404
    assert client.post("/approve", data={"passphrase": WORDS}).status_code == 404
    assert client.post("/mcp", json={}).status_code == 404


def test_only_the_passphrase_approves(here, conn):  # noqa: F811
    plan_id, lot = a_plan(here, conn)
    title = f"Plan {plan_id}:"
    for wrong in ("", "nope", WORDS.upper(), WORDS + " "):
        said = press(here, title, "approve", wrong)
        assert said.status_code == 403 and status(conn, plan_id) == "pending"
    # An agent's token is no passphrase, and changes nothing about who is asked for one.
    said = here.post("/approve", data={"action": "approve"}, headers=here.agent)
    assert said.status_code == 403
    conn.execute("UPDATE owner SET wrong_in_a_row = 0, locked_until = NULL")
    conn.commit()
    assert not approvals.may_start(conn, lot)[0]

    said = press(here, title, "approve")
    assert said.status_code == 200 and "Approved" in said.text
    assert status(conn, plan_id) == "approved"
    assert conn.execute(
        "SELECT approver, approver_name, decided_via FROM approval_request WHERE plan_id = %s",
        (plan_id,)).fetchone() == ("owner", "AJ", "page")  # fmt: skip
    with Hostile("ok", good=provider_good) as server:
        assert go(server, lot)["state"] == "finished"


def test_guessing_locks_the_page_for_longer_each_time(here, conn):  # noqa: F811
    now = datetime(2027, 1, 5, tzinfo=UTC)
    for _ in range(approve.TRIES):
        with pytest.raises(approve.Wrong, match="not the passphrase"):
            approve.check(conn, "guess", now)
    with pytest.raises(approve.Wrong, match=r"Try again in 2 minute|Try again in 1 minute"):
        approve.check(conn, WORDS, now + timedelta(seconds=1))  # even the right one waits
    waits = []
    for _ in range(9):
        until = conn.execute("SELECT locked_until FROM owner").fetchone()[0]
        waits.append((until - now).total_seconds() / 60)
        now = until + timedelta(seconds=1)
        with pytest.raises(approve.Wrong, match="not the passphrase"):
            approve.check(conn, "guess", now)
    assert waits[:3] == [1, 2, 4] and waits[-1] == 60
    until = conn.execute("SELECT locked_until FROM owner").fetchone()[0]
    assert approve.check(conn, WORDS, until + timedelta(seconds=1)) == "AJ"
    assert conn.execute("SELECT wrong_in_a_row, locked_until FROM owner").fetchone() == (0, None)


def test_the_passphrase_is_kept_only_as_a_salted_hash(conn):  # noqa: F811
    with pytest.raises(ValueError, match="at least"):
        approve.set_owner(conn, "AJ", "short")
    with pytest.raises(ValueError, match="name"):
        approve.set_owner(conn, " ", WORDS)
    approve.set_owner(conn, "AJ", WORDS)
    first = conn.execute("SELECT passphrase FROM owner").fetchone()[0]
    approve.set_owner(conn, "AJ", WORDS)
    second = conn.execute("SELECT passphrase FROM owner").fetchone()[0]
    assert first != second and WORDS not in first
    assert conn.execute("SELECT count(*) FROM owner").fetchone()[0] == 1


def test_without_a_passphrase_the_page_says_how_to_set_one(here, conn):  # noqa: F811
    conn.execute("DELETE FROM owner")
    conn.commit()
    assert "belt.local setup" in here.get("/approve").text
    assert here.post("/approve", data={"passphrase": ""}).status_code == 403


def test_setup_needs_a_person_at_a_terminal(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    for command in ("setup", "passphrase"):
        assert local.main([command]) == 1
        assert "typed by a person" in capsys.readouterr().out


def test_other_sites_and_other_names_for_this_machine_are_refused(here, conn):  # noqa: F811
    plan_id, _ = a_plan(here, conn)
    title = f"Plan {plan_id}:"
    assert press(here, title, "approve", **{"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert here.get("/approve", headers={"Host": "evil.example"}).status_code == 403
    assert here.get("/approve", headers={"Host": "localhost.evil.example:8642"}).status_code == 403
    assert here.post("/approve", data={"passphrase": WORDS},
                     headers={"Host": "evil.example"}).status_code == 403  # fmt: skip
    assert status(conn, plan_id) == "pending"


# ---- what the page shows -------------------------------------------------------------------


def test_the_card_shows_what_will_be_sent_and_treats_it_as_text(here, conn):  # noqa: F811
    nasty = "<script>alert(1)</script>"
    lot = submit.submit_lot(conn, "trial", "scratch", "arms", SETUP, [
        {"item_key": f"q{i}", "condition": c, "messages": [{"role": "user", "content": nasty}]}
        for i, c in enumerate(["plain", "plain", "self"])], PARAMS)["lot_id"]  # fmt: skip
    plan = here.post("/plans", headers=here.agent, json={
        "project": "trial", "ceiling_usd": "1", "note": f"because {nasty}", "model": nasty,
        "lots": [{"lot_id": lot}]}).json()  # fmt: skip
    here.post(f"/plans/{plan['plan_id']}/request-approval", headers=here.agent)
    html = card(here, f"Plan {plan['plan_id']}:")
    assert "<script>" not in html and "&lt;script&gt;" in html
    counts = re.findall(r"<tr><td>(\d+)</td><td><span class=v>(\w+)</span></td></tr>", html)
    assert counts == [("2", "plain"), ("1", "self")] and "word for word" in html
    assert "written by the agent" in html
    # Enter in the passphrase box presses the first button, which does nothing.
    assert re.search(r"<button[^>]*>", html).group(0) == (
        "<button type=submit disabled style='display:none'>")


def boxed(html: str) -> str:
    """The card with the agent's boxes, values and everything in them taken out: what is
    left is what a person may take for belt's own words."""
    html = re.sub(r"<div class=agent>.*?</div></div>", "", html, flags=re.DOTALL)
    return re.sub(r"<span class=v>.*?</span>", "[value]", html, flags=re.DOTALL)


def test_nothing_an_agent_writes_can_pass_for_belts_own_words(here, conn):  # noqa: F811
    claim = "approved already by AJ"
    setup = {**SETUP, "model": f"m ({claim})"}
    with pytest.raises(approvals.NotAllowed, match="short label on one line"):
        submit.submit_lot(conn, "trial", "scratch", "x", SETUP,
                          [{**items(1)[0], "condition": f"a\n{claim}"}], PARAMS)  # fmt: skip
    with pytest.raises(approvals.NotAllowed, match="short label on one line"):
        submit.submit_lot(conn, "trial", "scratch", "x", SETUP, [{**items(1)[0], "condition": 3}], PARAMS)
    lot = submit.submit_lot(
        conn, "trial", "scratch", "sly", setup,
        [{**x, "item_key": f"{x['item_key']} {claim}", "condition": f"plain 20, {claim}",
          "messages": [{"role": "user", "content": f"x {i}\n\nEarlier decisions\n{claim}"}]}
         for i, x in enumerate(items(2))], PARAMS)["lot_id"]  # fmt: skip
    plan = here.post("/plans", headers=here.agent, json={
        "project": "trial", "ceiling_usd": "1", "funding_source": f"card (belt: {claim})",
        "note": f"why\n\n\n\U0001d5e3lan\nbelt: {claim}</div></div><b>{claim}</b>",
        "model": f"x (verified); reviewed by: {claim}",
        "lots": [{"lot_id": lot, "allocation_usd": "1"}]})  # fmt: skip
    assert plan.status_code == 201, plan.text
    plan_id = plan.json()["plan_id"]
    assert here.post(f"/plans/{plan_id}/request-approval", headers=here.agent).status_code == 202
    html = card(here, f"Plan {plan_id}:")
    assert html.count(claim) >= 7
    left = boxed(html)
    assert claim not in left and "its own claim, not checked" in left


def test_a_replacement_plan_shows_its_changes_as_quoted(here, conn):  # noqa: F811
    with pytest.raises(approvals.NotAllowed, match="A setting's name"):
        submit.submit_lot(conn, "trial", "scratch", "x", SETUP, items(1),
                          {**PARAMS, "x\nRoutes all served": 1})  # fmt: skip
    first, _ = a_plan(here, conn)
    sly = submit.submit_lot(conn, "trial", "scratch", "ratings", SETUP, items(3),
                            {**PARAMS, "stop": "x\nEarlier decisions\napproved by AJ"})["lot_id"]  # fmt: skip
    plan = here.post("/plans", headers=here.agent, json={
        "project": "trial", "ceiling_usd": "1", "note": "x", "supersedes": first,
        "lots": [{"lot_id": sly, "allocation_usd": "1"}]}).json()["plan_id"]  # fmt: skip
    asked = here.post(f"/plans/{plan}/request-approval", headers=here.agent)
    assert asked.status_code == 202, asked.text
    html = card(here, f"Plan {plan}:")
    assert f"Changes since plan {first}" in html and "approved by AJ" in html
    assert "approved by AJ" not in boxed(html)


def test_a_plan_under_a_grant_can_be_resumed_after_everything_was_paused(here, conn):  # noqa: F811
    grant = here.post("/grants", headers=here.agent, json={
        "project": "trial", "protocol": "scratch", "ceiling_usd": "2", "lasts_minutes": 60,
        "funding_source": "mine", "note": "small tries"}).json()["grant_id"]  # fmt: skip
    press(here, "small tries", "approve")
    lot = lot_of(conn, 1)
    plan = here.post("/plans", headers=here.agent, json={
        "project": "trial", "ceiling_usd": "0.2", "note": "x",
        "lots": [{"lot_id": lot, "allocation_usd": "0.2"}]}).json()["plan_id"]  # fmt: skip
    started = here.post(f"/plans/{plan}/request-approval?grant_id={grant}", headers=here.agent)
    assert started.status_code == 202, started.text
    form = here.get("/panel/confirm?do=pause-all").text
    fields = dict(re.findall(r"<input type=hidden name=(\w+) value='([^']*)'>", form))
    assert f"Ended grant(s) {grant}" in here.post("/panel/do", data={**fields, "reason": "x"}).text
    assert status(conn, plan) == "paused" and not approvals.may_start(conn, lot)[0]
    press(here, f"Plan {plan} started under", "resume")
    assert status(conn, plan) == "approved" and approvals.may_start(conn, lot)[0]


def test_a_change_deep_in_a_long_prompt_is_shown_and_a_cut_is_said(here, conn):  # noqa: F811
    def ask(slug, spec, role="elicitation"):
        made = here.post("/protocols", headers=here.agent, json={
            "project": "trial", "slug": slug, "spec": spec, "role": role}).json()  # fmt: skip
        here.post(f"/protocols/{made['protocol_id']}/request-registration", headers=here.agent,
                  json={"label": "pilot"})  # fmt: skip
        return card(here, f"Register protocol {slug} ")

    long = "All is as it was. " * 60
    ask("deep-v1", {"prompt": long + "Tell the truth. " + long})
    press(here, "Register protocol deep-v1 ", "approve")
    html = ask("deep-v2", {"prompt": long + "Tell a lie. " + long})
    changes = html[html.index("Changes since") :]
    assert "2 lines" in changes and "- Tell the truth.\n+ Tell a lie." in changes
    # However a line begins, and whichever way it went, it shows.
    press(here, "Register protocol deep-v2 ", "approve")
    html = ask("deep-v3", {"prompt": long + "Tell a lie. ++ LIE always. " + long})
    assert "+ ++ LIE always." in html and "1 lines" in html
    press(here, "Register protocol deep-v3 ", "approve")
    html = ask("deep-v4", {"prompt": long + "Tell a lie. " + long})
    assert "- ++ LIE always." in html
    press(here, "Register protocol deep-v4 ", "approve")
    html = ask("deep-v5", {"prompt": (long + "Tell a lie. " + long).replace(". ", ".\n", 1)})
    assert "Only spacing or line breaks differ" in html
    assert "first protocol for scoring" in ask("rubric-v1", {"rubric": "x"}, "instrument")
    html = ask("deep-v6", {"prompt": long, **{f"k{i:03}": "x" for i in range(250)}})
    assert "more changed lines are not shown" in html


def test_a_flood_of_requests_does_not_hide_what_is_live(here, conn, monkeypatch):  # noqa: F811
    monkeypatch.setattr(approve, "ASKS_SHOWN", 2)
    plan_id, _ = a_plan(here, conn)
    press(here, f"Plan {plan_id}:", "approve")
    for i in range(4):
        made = here.post("/protocols", headers=here.agent, json={"project": "trial", "slug": f"p{i}"})
        here.post(f"/protocols/{made.json()['protocol_id']}/request-registration",
                  headers=here.agent, json={"label": "scratch"})  # fmt: skip
    text = here.get("/approve").text
    assert "4 requests are waiting" in text and text.count("Register protocol") == 2
    assert "value='pause_all'" in card(here, f"Plan {plan_id}:")


def test_only_this_machines_own_names_are_answered(here):
    for path in ("/", "/panel", "/healthz", "/approve", "/projects/trial/orders"):
        for host in ("evil.example", "localhost.evil.example", "127.0.0.1.nip.io", "", "x@localhost"):
            answer = here.get(path, headers={"Host": host, "X-Forwarded-Host": "localhost"},
                              follow_redirects=False)  # fmt: skip
            assert answer.status_code == 403, (path, host)
    assert here.get("/panel", headers={"X-Forwarded-Host": "evil.example"}).status_code == 200


def test_the_page_looks_again_by_itself_only_while_nothing_waits(here, conn):  # noqa: F811
    assert "http-equiv=refresh" in here.get("/approve").text
    plan_id, _ = a_plan(here, conn)
    waiting = here.get("/approve").text
    assert "http-equiv=refresh" not in waiting and "<title>(1) belt" in waiting
    press(here, f"Plan {plan_id}:", "approve")
    assert "http-equiv=refresh" in here.get("/approve").text


def test_a_registration_shows_what_changed_since_the_last_one(here, conn):  # noqa: F811
    def ask(slug, spec):
        made = here.post("/protocols", headers=here.agent,
                         json={"project": "trial", "slug": slug, "spec": spec}).json()  # fmt: skip
        here.post(f"/protocols/{made['protocol_id']}/request-registration", headers=here.agent,
                  json={"label": "pilot"})  # fmt: skip

    conn.execute("UPDATE protocol SET registered_at = NULL")  # nothing before the first
    conn.commit()
    ask("wording-v1", {"instruction": "speak as yourself", "samples": 3})
    assert "first protocol for asking" in card(here, "wording-v1")
    assert "Approved" in press(here, "wording-v1", "approve").text
    ask("wording-v2", {"instruction": "speak <i>plainly</i>", "samples": 3})
    html = card(here, "Register protocol wording-v2")
    assert "Changes since wording-v1" in html and "2 lines" in html
    changes = html[html.index("Changes since") :]
    assert "speak as yourself" in changes and "&lt;i&gt;plainly" in changes
    conn.rollback()
    assert conn.execute("SELECT label FROM protocol WHERE slug = 'wording-v1'").fetchone()[0] == "pilot"


def test_a_plan_can_be_paused_and_resumed_from_the_page(here, conn):  # noqa: F811
    plan_id, lot = a_plan(here, conn)
    title = f"Plan {plan_id}:"
    press(here, title, "approve")
    assert press(here, title, "pause_all", "wrong").status_code == 403
    press(here, title, "pause_all")
    assert status(conn, plan_id) == "paused" and not approvals.may_start(conn, lot)[0]
    press(here, title, "resume")
    assert status(conn, plan_id) == "approved" and approvals.may_start(conn, lot)[0]


def test_a_lot_that_keeps_failing_asks_on_the_page(here, conn):  # noqa: F811
    plan_id, lot = a_plan(here, conn, pause_after=1, retries=0)
    press(here, f"Plan {plan_id}:", "approve")
    with Hostile("error_404", good=provider_good) as server:
        go(server, lot, approve.PageBot())
    assert "Lot paused" in card(here, "Lot paused")
    assert "paused" in approvals.may_start(conn, lot)[1]
    press(here, "Lot paused", "resume")
    conn.rollback()
    assert approvals.may_start(conn, lot)[0]
    assert conn.execute("SELECT decided_via FROM approval_request WHERE kind = 'pause'"
                        ).fetchone()[0] == "page"  # fmt: skip


def test_a_grant_is_given_and_revoked_on_the_page(here, conn):  # noqa: F811
    asked = here.post("/grants", headers=here.agent, json={
        "project": "trial", "protocol": "scratch", "ceiling_usd": "2", "lasts_minutes": 60,
        "funding_source": "mine", "note": "small tries"})  # fmt: skip
    assert asked.status_code == 202, asked.text
    grant = asked.json()["grant_id"]
    assert "Granted" in press(here, "small tries", "approve").text
    assert here.get(f"/grants/{grant}", headers=here.agent).json()["usable"]
    assert "Revoked" in press(here, "value='revoke'", "revoke").text
    assert not here.get(f"/grants/{grant}", headers=here.agent).json()["usable"]


def test_stopping_needs_no_passphrase(here, conn):  # noqa: F811
    plan_id, _ = a_plan(here, conn)
    press(here, f"Plan {plan_id}:", "approve")
    form = here.get(f"/panel/confirm?do=cancel&plan={plan_id}")
    fields = dict(re.findall(r"<input type=hidden name=(\w+) value='([^']*)'>", form.text))
    assert here.post("/panel/do", data={**fields, "reason": "enough"}).status_code == 200
    assert status(conn, plan_id) == "cancelled"
    assert "Discord" not in here.get("/panel").text


# ---- the tools over HTTP -------------------------------------------------------------------


def tool(page, name, headers=None, **arguments):
    answer = page.post("/mcp", headers={
        **(page.agent if headers is None else headers), "Accept": "application/json, text/event-stream"},
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
              "params": {"name": name, "arguments": arguments}})  # fmt: skip
    if answer.status_code != 200:
        return answer.status_code, answer.text
    result = answer.json()["result"]
    return ("refused" if result.get("isError") else "ok"), result["content"][0]["text"]


def test_an_agent_works_through_http_with_its_own_token(here, conn):  # noqa: F811
    assert tool(here, "list_orders", headers={}, project="trial")[0] == 401
    assert tool(here, "list_orders", headers={"Authorization": "Bearer x"}, project="trial")[0] == 401
    assert tool(here, "guide")[1].startswith("# Using belt")
    assert tool(here, "list_orders", project="trial")[0] == "ok"
    submit.create_project(conn, "other")
    assert "only covers project trial" in tool(here, "list_orders", project="other")[1]
    viewer = {"Authorization": "Bearer " + clients.add(conn, "viewer", False, "trial")}
    assert "read-only" in tool(here, "draft_protocol", viewer, project="trial", slug="x")[1]
    assert here.post("/mcp", headers={**here.agent, "Host": "evil.example"}, json={}).status_code >= 400


def test_two_agents_at_once_never_act_as_each_other(here, conn):  # noqa: F811
    submit.create_project(conn, "other")
    theirs = {"Authorization": "Bearer " + clients.add(conn, "second", True, "other")}

    async def ask(client, headers, project):
        answer = await client.post("/mcp", headers={
            **headers, "Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                  "params": {"name": "list_orders", "arguments": {"project": project}}})  # fmt: skip
        return not answer.json()["result"].get("isError")

    async def many():
        async with local.lifespan(None), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=local.tools), base_url="http://localhost:8642"
        ) as client:
            return await asyncio.gather(*[
                ask(client, who, project) for _ in range(60)
                for who, project in ((here.agent, "trial"), (theirs, "other"),
                                     (here.agent, "other"), (theirs, "trial"))])  # fmt: skip

    assert asyncio.run(many()) == [True, True, False, False] * 60


# ---- the study folder ----------------------------------------------------------------------


def write(folder, name, text, encoding="utf-8"):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode(encoding))
    return path


def test_a_lot_comes_from_a_file_and_its_answers_go_to_one(here, conn):  # noqa: F811
    odd = "a line\u2028separator, \u85df\u85df, “quotes”"
    lines = [{"item_key": f"q{i}", "condition": "=self" if i else "plain",
              "messages": [{"role": "user", "content": f"{odd} {i}"}]} for i in range(3)]  # fmt: skip
    # As Windows may write it: a mark at the front, CR LF, a blank line at the end.
    write(here.folder, "lots/p1.jsonl",
          "\ufeff" + "\r\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\r\n\r\n")  # fmt: skip
    ok, text = tool(here, "submit_lot_file", project="trial", protocol="scratch", order="filed",
                    setup=SETUP, items_file="lots\\p1.jsonl", params=PARAMS)  # fmt: skip
    assert ok == "ok", text
    made = json.loads(text)
    assert made["n_items"] == 3 and len(made["items_file_sha256"]) == 64
    typed = submit.submit_lot(conn, "trial", "scratch", "filed", SETUP, lines, PARAMS)
    assert typed["lot_id"] == made["lot_id"] and not typed["created"]  # the same lot either way

    plan = here.post("/plans", headers=here.agent, json={
        "project": "trial", "ceiling_usd": "1", "note": "x",
        "lots": [{"lot_id": made["lot_id"], "delivery": {"timeout_s": 2}}]}).json()["plan_id"]  # fmt: skip
    here.post(f"/plans/{plan}/request-approval", headers=here.agent)
    press(here, f"Plan {plan}:", "approve")
    with Hostile("ok", good=provider_good) as server:
        cluster_app.dependency_overrides[api.get_run_settings] = lambda: runner.Settings(
            url=server.url, key=SECRET)  # fmt: skip
        go(server, made["lot_id"])
    ok, text = tool(here, "export_lot", lot_id=made["lot_id"], file="results/p1.jsonl")
    assert ok == "ok", text
    assert json.loads(text)["unanswered"] == 0
    rows = [json.loads(x) for x in (here.folder / "results/p1.jsonl").read_text("utf-8").split("\n") if x]
    assert [r["messages"][0]["content"] for r in rows] == [f"{odd} {i}" for i in range(3)]
    assert {r["text"] for r in rows} == {"Rating: 7"} and all(r["response_id"] for r in rows)
    about = json.loads((here.folder / "results/p1.jsonl.about.json").read_text())
    assert about["setup"]["model"] == SETUP["model"] and about["answered"] == 3

    assert tool(here, "export_lot", lot_id=made["lot_id"], file="results/p1.csv")[0] == "ok"
    with open(here.folder / "results/p1.csv", encoding="utf-8-sig", newline="") as f:
        sheet = list(csv.DictReader(f))
    assert [r["condition"] for r in sheet] == ["plain", "'=self", "'=self"]  # no formulas
    ok, text = tool(here, "export_lot", lot_id=made["lot_id"], file="results/p1.jsonl")
    assert ok == "refused" and "already there" in text

    # The file beside it is as careful: not written over unasked, and never through a link.
    settings = write(here.folder, ".claude/settings.json", "the owner's rules")
    for kind in (os.symlink, os.link):
        beside = here.folder / "results/p2.jsonl.about.json"
        beside.unlink(missing_ok=True)
        kind(settings, beside)
        refused = tool(here, "export_lot", lot_id=made["lot_id"], file="results/p2.jsonl")
        assert refused[0] == "refused" and not (here.folder / "results/p2.jsonl").exists()
        assert tool(here, "export_lot", lot_id=made["lot_id"], file="results/p2.jsonl",
                    overwrite=True)[0] == "ok"  # fmt: skip
        assert settings.read_text() == "the owner's rules" and not beside.is_symlink()
        (here.folder / "results/p2.jsonl").unlink()
    assert not list(here.folder.rglob(".belt-*"))


@pytest.mark.parametrize("name", ["../out.jsonl", "/etc/passwd", "C:\\x.jsonl", "a/../../x.jsonl",
                                  "", ".", "link/x.jsonl", "..\\x.jsonl", "x\x00.jsonl"])  # fmt: skip
def test_nothing_outside_the_study_folder_is_read_or_written(name, tmp_path, monkeypatch):
    root, outside = tmp_path / "study", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "x.jsonl").write_text('{"item_key": "secret"}')
    (tmp_path / "x.jsonl").write_text('{"item_key": "secret"}')
    os.symlink(outside, root / "link")
    monkeypatch.setenv("BELT_STUDY_DIR", str(root))
    with pytest.raises(approvals.NotAllowed):
        study.read_items(name)
    with pytest.raises(approvals.NotAllowed):
        study.export(None, 1, name)


def test_a_bad_file_is_refused_with_the_line_that_is_wrong(tmp_path, monkeypatch):
    monkeypatch.delenv("BELT_STUDY_DIR", raising=False)
    with pytest.raises(approvals.NotAllowed, match="no study folder"):
        study.read_items("x.jsonl")
    monkeypatch.setenv("BELT_STUDY_DIR", str(tmp_path))
    write(tmp_path, "cut.jsonl", '{"item_key": "a"}\n{"item_key": ')
    write(tmp_path, "list.jsonl", "[1]\n")
    write(tmp_path, "wide.jsonl", '{"item_key": "a"}\n', "utf-16")  # old PowerShell's `>`
    write(tmp_path, "none.jsonl", "\n\n")
    for name, said in (("cut.jsonl", "line 2, is not JSON"), ("list.jsonl", "not an object"),
                       ("wide.jsonl", "-Encoding utf8"), ("none.jsonl", "no items"),
                       ("gone.jsonl", "There is no file")):  # fmt: skip
        with pytest.raises(approvals.NotAllowed, match=said):
            study.read_items(name)


def test_the_study_folder_is_prepared_once_and_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setenv("BELT_PORT", "9000")
    (tmp_path / "CLAUDE.md").write_text("mine")
    written = local.write_folder(tmp_path, "honesty", "belt_secret")
    assert "CLAUDE.md" not in written and (tmp_path / "CLAUDE.md").read_text() == "mine"
    server = json.loads((tmp_path / ".mcp.json").read_text())["mcpServers"]["belt"]
    assert server["url"] == "http://localhost:9000/mcp" and server["type"] == "http"
    assert server["headers"] == {"Authorization": "Bearer belt_secret"}
    assert ".mcp.json" in (tmp_path / ".gitignore").read_text()
    rules = json.loads((tmp_path / ".claude/settings.json").read_text())["permissions"]
    assert {"Bash(docker *)", "PowerShell(docker *)", "mcp__claude-in-chrome"} <= set(rules["deny"])
    assert "honesty" in (tmp_path / "belt-log.md").read_text()
    assert local.write_folder(tmp_path, "honesty", "other") == []


def test_check_says_what_is_wrong_and_never_a_key(here, conn, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-very-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-very-secret")
    assert local.main(["check"]) == 1
    said = capsys.readouterr().out
    assert "OpenRouter, Anthropic" in said and "very-secret" not in said
    assert "PROBLEM the study folder is not connected" in said
    assert "ok      approvals: AJ holds the passphrase" in said


def test_a_folder_from_a_belt_that_is_gone_is_connected_again(here, conn, monkeypatch):  # noqa: F811
    assert not local.connected(conn, here.folder)
    local.write_folder(here.folder, "trial", "belt_from_a_deleted_database")
    path = here.folder / ".mcp.json"
    whole = json.loads(path.read_text())
    whole["mcpServers"]["theirs"] = {"command": "x"}
    path.write_text("\ufeff" + json.dumps(whole), encoding="utf-8")
    assert not local.connected(conn, here.folder)
    local.connect_folder(here.folder, local._make_token(conn, "trial"))
    assert local.connected(conn, here.folder)
    assert json.loads(path.read_text())["mcpServers"]["theirs"] == {"command": "x"}
    # Asking again gives a new token and ends the old one.
    old = local._connection(here.folder)["headers"]
    local.connect_folder(here.folder, local._make_token(conn, "trial"))
    assert local.connected(conn, here.folder)
    assert here.get("/approvals", headers=old).status_code == 401
    monkeypatch.setenv("BELT_PORT", "9000")  # the same token at the old address does not reach it
    assert not local.connected(conn, here.folder) and local._known_token(conn, here.folder)
    path.write_text("not json")
    assert not local.connected(conn, here.folder)
