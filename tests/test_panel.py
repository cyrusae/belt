"""The break-glass page: it shows what is running, stops things, and starts nothing."""

import re

import pytest
from fastapi.testclient import TestClient

from belt import approvals, panel
from belt.app import app
from tests.hostile import Hostile, provider_good
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_runner import approve, go, lot_of, pause_tap, world  # noqa: F401


@pytest.fixture
def page(conn, world, monkeypatch):  # noqa: F811
    i = conn.info
    monkeypatch.setenv(
        "BELT_DSN", f"postgresql://{i.user}:{i.password}@{i.host}:{i.port}/{i.dbname}"
    )
    monkeypatch.setenv("BELT_PANEL", "on")
    monkeypatch.delenv("BELT_BOT_URL", raising=False)  # the page is for when there is no bot
    return TestClient(app)


def press(page, do, **target):
    """Go through the two steps as a person would: open the confirm page, submit its form."""
    query = "&".join(f"{k}={v}" for k, v in {"do": do, **target}.items())
    form = page.get(f"/panel/confirm?{query}")
    assert form.status_code == 200
    fields = dict(re.findall(r"<input type=hidden name=(\w+) value='([^']*)'>", form.text))
    return page.post("/panel/do", data={**fields, "reason": "stop <b>now</b>"})


def test_the_page_is_off_unless_switched_on_and_answers_only_for_its_host(page, monkeypatch):
    assert page.get("/panel").status_code == 200
    monkeypatch.setenv("BELT_PANEL_HOST", "belt.dawnfire.casa")
    assert page.get("/panel").status_code == 404
    assert page.get("/panel", headers={"X-Forwarded-Host": "belt.dawnfire.casa"}).status_code == 200
    monkeypatch.setenv("BELT_PANEL", "off")
    for path in ("/panel", "/panel/confirm?do=pause-all"):
        assert page.get(path, headers={"X-Forwarded-Host": "belt.dawnfire.casa"}).status_code == 404
    assert page.post("/panel/do", data={"do": "pause-all"}).status_code == 404


def test_it_shows_what_is_running_and_what_it_cost_but_never_an_answer(conn, world, page):  # noqa: F811
    lot_id = lot_of(conn, 3)
    plan_id = approve(conn, world, [lot_id, lot_of(conn, 2, order="later")])  # one lot unsent
    with Hostile("ok", good=provider_good) as server:
        go(server, lot_id)
    conn.execute(
        "INSERT INTO run (lot_id, plan_id, state, reserved_usd, started_at) "
        "VALUES (%s, %s, 'submitted', 0.25, now())",
        (lot_id, plan_id),
    )
    conn.commit()
    seen = page.get("/panel")
    text = re.sub(r"<[^>]+>", " ", seen.text)
    assert f"Plan {plan_id}" in text and "in trial" in text and "approved" in text
    assert "1  batch(es) at a provider" in text and "$0.25 set aside" in text
    assert "under $0.01" in text  # spent: real but tiny, never shown as nothing
    assert "ratings" in text and "3 items" in text and "scratch" in text  # the lot, the protocol
    assert "Rating: 7" not in seen.text and "Rate 0" not in seen.text  # no answers, no prompts
    assert "no approval bot is configured" in text.lower()
    assert "script" not in seen.text.lower() and seen.headers["cache-control"] == "no-store"
    assert "default-src 'none'" in seen.headers["content-security-policy"]
    # Nothing on it can start anything.
    assert not re.search(
        r"approve|resume|grant", " ".join(re.findall(r"href='([^']+)'", seen.text))
    )


def test_looking_changes_nothing_and_a_stop_takes_two_steps(conn, world, page):  # noqa: F811
    lot_id = lot_of(conn, 2)
    plan_id = approve(conn, world, [lot_id])
    assert page.get(f"/panel/confirm?do=cancel&plan={plan_id}").status_code == 200
    assert page.get("/panel/confirm?do=pause-all").status_code == 200
    assert page.get("/panel/do").status_code == 405  # a link cannot do it
    conn.rollback()
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "approved"

    done = press(page, "cancel", plan=plan_id)
    assert done.status_code == 200 and f"Plan {plan_id} is cancelled" in done.text
    assert "could not be told yet" in done.text  # no bot here; the notice is owed
    conn.rollback()
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "cancelled"
    notice = count(conn, "SELECT body FROM owed_notice")
    assert notice["why"][0]["text"] == "stop <b>now</b>"  # stored as typed
    assert notice["requester"][0]["value"] == "the owner, from the panel"
    assert "already cancelled" in press(page, "cancel", plan=plan_id).text


def test_a_stop_needs_a_fresh_token_from_this_page(conn, world, page, monkeypatch):  # noqa: F811
    lot_id = lot_of(conn, 2)
    plan_id = approve(conn, world, [lot_id])
    body = {"do": "cancel", "plan": str(plan_id), "lot": "", "reason": "x"}
    assert page.post("/panel/do", data=body).status_code == 400  # no token
    stolen = panel._token("pause-all", "all")  # a token for something else
    assert page.post("/panel/do", data={**body, "token": stolen}).status_code == 400
    old = panel._token("cancel", str(plan_id), moment=1)  # long expired
    assert page.post("/panel/do", data={**body, "token": old}).status_code == 400
    good = panel._token("cancel", str(plan_id))
    crossed = page.post("/panel/do", data={**body, "token": good},
                        headers={"Sec-Fetch-Site": "cross-site"})  # fmt: skip
    assert crossed.status_code == 403
    conn.rollback()
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "approved"
    assert page.post("/panel/do", data={**body, "token": good}).status_code == 200


def test_pause_everything_and_halting_one_lot(conn, world, page):  # noqa: F811
    a, b = lot_of(conn, 4, order="a"), lot_of(conn, 2, order="b")
    plan_id = approve(conn, world, [a, b], concurrency=1)
    halted = press(page, "halt", plan=plan_id, lot=a)
    assert halted.status_code == 200 and "The lot is halted" in halted.text
    with Hostile("ok", good=provider_good) as server:
        with pytest.raises(approvals.NotAllowed, match="was halted"):
            go(server, a)
        assert "already halted" in press(page, "halt", plan=plan_id, lot=a).text
        assert go(server, b)["ok"] == 2  # the rest of the plan carries on
    # Every lot is now sealed or halted, so the plan is completed and nothing is left to stop.
    assert "is not under a live plan" in press(page, "halt", plan=plan_id, lot=a).text
    plan_id = approve(conn, world, [lot_of(conn, 2, order="c")], ceiling=6)

    paused = press(page, "pause-all")
    assert f"Paused plan(s) {plan_id}" in paused.text
    text = re.sub(r"<[^>]+>", " ", page.get("/panel").text)
    assert "paused" in text and "Pause everything" not in text  # nothing left to pause
    assert "nothing to pause" in press(page, "pause-all").text


def test_a_lot_halted_while_its_run_is_sending_stops_before_the_next_request(conn, world, page):  # noqa: F811
    lot_id = lot_of(conn, 6)
    plan_id = approve(conn, world, [lot_id], concurrency=1)

    def halt_on_the_second(path, n):
        if n == 1:
            assert press(page, "halt", plan=plan_id, lot=lot_id).status_code == 200
        return "ok"

    with Hostile(halt_on_the_second, good=provider_good) as server:
        done = go(server, lot_id)
        assert len(server.requests) == 2
    assert (done["state"], done["ok"], done["not_sent"]) == ("lot_halted", 2, 4)


def test_halting_a_paused_lot_answers_its_question(conn, world, page):  # noqa: F811
    lot_id = lot_of(conn, 3)
    plan_id = approve(conn, world, [lot_id], concurrency=1, pause_after=1, retries=0)
    with Hostile("error_500_html", good=provider_good) as server:
        go(server, lot_id, world)
    assert press(page, "halt", plan=plan_id, lot=lot_id).status_code == 200
    conn.rollback()
    status, via = conn.execute(
        "SELECT status, decided_via FROM approval_request WHERE kind = 'pause'").fetchone()  # fmt: skip
    assert (status, via) == ("denied", "the owner, from the panel")
    assert pause_tap(conn, world, "resume")["status"] == "ended"  # too late to resume it


def test_bad_addresses_are_not_found_and_a_reason_is_never_run_as_markup(conn, world, page):  # noqa: F811
    for path in ("/panel/confirm?do=approve&plan=1", "/panel/confirm?do=cancel&plan=1%20OR%201",
                 "/panel/confirm?do=halt&plan=1", "/panel/confirm?do=cancel"):  # fmt: skip
        assert page.get(path).status_code == 404, path
    lot_id = lot_of(conn, 1)
    plan_id = approve(conn, world, [lot_id])
    conn.execute("UPDATE plan_lot SET state_note = '<script>x</script>'")
    conn.commit()
    assert "<script" not in page.get("/panel").text
    assert "<b>now</b>" not in press(page, "cancel", plan=plan_id).text


def test_with_no_database_it_says_so_plainly(page, monkeypatch):
    monkeypatch.setenv("BELT_DSN", "postgresql://belt:belt@127.0.0.1:1/belt")
    seen = page.get("/panel")
    assert seen.status_code == 503 and "cannot read its database" in seen.text


# ---- Cloudflare Access ----------------------------------------------------------------------

TEAM, AUD = "example-team", "a" * 64


@pytest.fixture
def access(page, monkeypatch):
    """The page with Access switched on, and a way to make tokens as Cloudflare would."""
    import time

    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    ours, theirs = (rsa.generate_private_key(public_exponent=65537, key_size=2048) for _ in "ab")
    monkeypatch.setenv("BELT_PANEL_ACCESS_TEAM", TEAM)
    monkeypatch.setenv("BELT_PANEL_ACCESS_AUD", AUD)
    monkeypatch.setattr(panel, "_keys", (time.monotonic(), {"k1": ours.public_key()}))

    def token(key=ours, kid="k1", **change):
        claims = {"aud": [AUD], "iss": f"https://{TEAM}.cloudflareaccess.com",
                  "iat": int(time.time()), "exp": int(time.time()) + 600,
                  "email": "owner@example.com", **change}  # fmt: skip
        claims = {k: v for k, v in claims.items() if v is not None}
        return jwt.encode(claims, key, algorithm="RS256", headers={"kid": kid})

    token.other_key = theirs
    return token


def test_with_access_on_only_a_request_cloudflare_signed_gets_in(page, access):
    import time

    import jwt

    assert page.get("/panel").status_code == 403  # reached the pod some other way
    good = {"Cf-Access-Jwt-Assertion": access()}
    assert page.get("/panel", headers=good).status_code == 200
    page.cookies.set("CF_Authorization", access())  # a browser carries it as a cookie too
    assert page.get("/panel").status_code == 200
    page.cookies.clear()

    refused = {
        "signed by someone else": access(key=access.other_key),
        "for another application": access(aud=["b" * 64]),
        "from another team": access(iss="https://other.cloudflareaccess.com"),
        "expired": access(exp=int(time.time()) - 10),
        "no expiry at all": access(exp=None),
        "not a token": "hello",
        "unsigned": jwt.encode({"aud": [AUD]}, None, algorithm="none", headers={"kid": "k1"}),
    }
    for why, bad in refused.items():
        got = page.get("/panel", headers={"Cf-Access-Jwt-Assertion": bad})
        assert got.status_code == 403, why
        assert "Plan" not in got.text, why
    unknown = page.get("/panel", headers={"Cf-Access-Jwt-Assertion": access(kid="k9")})
    assert unknown.status_code == 503  # a key belt has not seen: it cannot check, so no


def test_a_stop_needs_the_sign_in_too(conn, world, page, access):  # noqa: F811
    lot_id = lot_of(conn, 1)
    plan_id = approve(conn, world, [lot_id])
    body = {"do": "cancel", "plan": str(plan_id), "lot": "", "reason": "x",
            "token": panel._token("cancel", str(plan_id))}  # fmt: skip
    assert page.post("/panel/do", data=body).status_code == 403
    assert page.get(f"/panel/confirm?do=cancel&plan={plan_id}").status_code == 403
    conn.rollback()
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "approved"
    done = page.post("/panel/do", data=body, headers={"Cf-Access-Jwt-Assertion": access()})
    assert done.status_code == 200 and "cancelled" in done.text


def test_a_half_finished_setup_is_closed_not_open(page, access, monkeypatch):
    monkeypatch.delenv("BELT_PANEL_ACCESS_AUD")
    got = page.get("/panel", headers={"Cf-Access-Jwt-Assertion": access()})
    assert got.status_code == 503 and "not set up" in got.text
    monkeypatch.setenv("BELT_PANEL_ACCESS_AUD", AUD)
    monkeypatch.setattr(panel, "_keys", (0.0, {}))  # Cloudflare's keys cannot be had

    def down(*a, **k):
        raise panel.OutsideError("unreachable", answered=False)

    monkeypatch.setattr(panel, "fetch_json", down)
    assert page.get("/panel", headers={"Cf-Access-Jwt-Assertion": access()}).status_code == 503


def test_the_page_can_be_narrowed_to_named_accounts(page, access, monkeypatch):
    monkeypatch.setenv("BELT_PANEL_ACCESS_EMAILS", "owner@example.com, second@example.com")
    assert page.get("/panel", headers={"Cf-Access-Jwt-Assertion": access()}).status_code == 200
    other = access(email="someone@example.com")
    assert page.get("/panel", headers={"Cf-Access-Jwt-Assertion": other}).status_code == 403


def test_the_home_network_is_let_in_only_if_told_to(conn, world, page, access, monkeypatch):  # noqa: F811
    edge = {"CF-Ray": "8f1a2b3c4d5e6f70-SEA", "CF-Connecting-IP": "203.0.113.9"}
    assert page.get("/panel").status_code == 403  # not by default
    monkeypatch.setenv("BELT_PANEL_TRUST_DIRECT", "on")
    assert page.get("/panel").status_code == 200  # no token, not via Cloudflare: the LAN

    # Anything Cloudflare carried still needs Access's token, whatever the setting. This is
    # what protects the page if the tunnel is ever set up without Access in front.
    assert page.get("/panel", headers=edge).status_code == 403
    for one in ("CF-Ray", "CF-Connecting-IP", "CDN-Loop", "CF-Visitor"):
        assert page.get("/panel", headers={one: "x"}).status_code == 403, one
    assert (
        page.get("/panel", headers={**edge, "Cf-Access-Jwt-Assertion": access()}).status_code == 200
    )

    # A token that is present must be good: there is no falling back to "it's the LAN".
    bad = access(key=access.other_key)
    assert page.get("/panel", headers={"Cf-Access-Jwt-Assertion": bad}).status_code == 403
    page.cookies.set("CF_Authorization", bad)
    assert page.get("/panel").status_code == 403
    page.cookies.clear()

    # And a stop from the LAN works with no sign-in.
    lot_id = lot_of(conn, 1)
    plan_id = approve(conn, world, [lot_id])
    assert "is cancelled" in press(page, "cancel", plan=plan_id).text


def test_the_lan_works_before_the_cloudflare_side_is_set_up(page, access, monkeypatch):
    monkeypatch.setenv("BELT_PANEL_TRUST_DIRECT", "on")
    monkeypatch.delenv("BELT_PANEL_ACCESS_AUD")
    assert page.get("/panel").status_code == 200
    through = page.get("/panel", headers={"CF-Ray": "x", "Cf-Access-Jwt-Assertion": access()})
    assert through.status_code == 503 and "not set up" in through.text
