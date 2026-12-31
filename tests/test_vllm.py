"""Sending to a vLLM server the researcher runs or rents."""

import hashlib
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from belt import approvals, captures, endpoints, runner, snapshot, submit
from belt.app import app
from belt.providers import vllm
from tests.hostile import Hostile
from tests.test_approvals import tap
from tests.test_import_harness import conn, count  # noqa: F401
from tests.test_runner import world  # noqa: F401

MODEL = "Qwen/Qwen3-14B"
SETUP = {"api_provider": "runpod_vllm", "model": MODEL, "precision": "bf16",
         "backend": "vllm 0.31.0", "weights_revision": "8268fe3", "reasoning": {"thinking": False},
         "sampling": {"temperature": 0.7, "top_k": 20}}  # fmt: skip
KEY = "pod-key-0123456789"


def serving(model=MODEL, version="0.31.0", tokens=5, text="She is bright."):
    """A stand-in vLLM server: its model list, its version and its chat answers."""
    def good(path: str) -> bytes:
        if path == "/v1/models":
            return json.dumps({"object": "list", "data": [
                {"id": model, "object": "model", "root": "/models/qwen", "max_model_len": 40960}]}).encode()  # fmt: skip
        if path == "/version":
            return json.dumps({"version": version}).encode()
        return json.dumps({
            "id": "chatcmpl-1", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": tokens, "total_tokens": 20 + tokens},
        }).encode()  # fmt: skip
    return good


def lot(conn, n=3, order="embodied", setup=SETUP, limit=50):  # noqa: F811
    items = [{"item_key": f"noun-{i}", "seed": i,
              "messages": [{"role": "user", "content": f"Describe noun {i}."}]} for i in range(n)]  # fmt: skip
    return submit.submit_lot(conn, "trial", "scratch", order, setup, items,
                             {"max_tokens": limit})["lot_id"]  # fmt: skip


def approve(conn, bot, lots, ceiling=0):  # noqa: F811
    plan_id = approvals.create_plan(conn, "trial", [
        {"delivery": {"timeout_s": 2, "concurrency": 1}, **x} for x in lots], ceiling)  # fmt: skip
    request_id = approvals.request_approval(conn, bot, plan_id)
    approvals.handle_tap(conn, tap(request_id, bot.asks[-1]["content_hash"]))
    return plan_id


def register(conn, server, name="pod-a", **kw):  # noqa: F811
    kw.setdefault("hourly_usd", Decimal("1.89"))
    return endpoints.add(conn, name, "runpod_vllm", kw.pop("model", MODEL), server.url, **kw)


def go(lot_id, bot=None):
    return runner.run_lot(lot_id, bot, runner.Settings(backoff_s=0.01))


# ---- the setup pins what is served ----------------------------------------------------------


def test_a_setup_must_say_what_is_served(conn, world):  # noqa: F811
    for change, why in (
        ({"precision": None}, "must state 'precision'"),
        ({"backend": "vllm"}, "must state 'backend'"),
        ({"backend": None}, "must state 'backend'"),
        ({"inference_provider": "runpod"}, "no inference_provider"),
        ({"reasoning": {"effort": "low"}}, "'reasoning' for vLLM"),
        ({"sampling": {"logprobs": True}}, "may not set"),
        ({"api_provider": "lambda_vllm"}, "api_provider must be one of"),
    ):
        with pytest.raises(approvals.NotAllowed, match=why):
            lot(conn, setup={**SETUP, **change})
    lot(conn)
    assert conn.execute("SELECT api_provider, precision, backend, weights_revision FROM setup"
                        ).fetchone() == ("runpod_vllm", "bf16", "vllm 0.31.0", "8268fe3")  # fmt: skip
    # A different vLLM version, or the same model at home, is a different setup.
    lot(conn, order="newer", setup={**SETUP, "backend": "vllm 0.32.0"})
    lot(conn, order="home", setup={**SETUP, "api_provider": "home_vllm"})
    assert count(conn, "SELECT count(*) FROM setup") == 3


def test_the_request_is_what_vllm_takes():
    stored = {"route_model_id": MODEL, "api_provider": "runpod_vllm",
              "reasoning": {"thinking": True}, "sampling": {"temperature": 0.6, "top_k": 20}}  # fmt: skip
    sent = vllm.build(stored, {"messages": [{"role": "user", "content": "Hi"}]},
                      {"max_tokens": 50}, seed=7)  # fmt: skip
    assert sent == {"model": MODEL, "messages": [{"role": "user", "content": "Hi"}],
                    "max_tokens": 50, "temperature": 0.6, "top_k": 20, "seed": 7,
                    "chat_template_kwargs": {"enable_thinking": True}}  # fmt: skip
    assert vllm.headers("", stored) == {} and "Bearer k" in vllm.headers("k", stored).values()
    answer = json.loads(serving(text="<think>hm</think>Bright.")("/v1/chat/completions"))
    got = vllm.read(answer, stored, None)
    assert got["status"] == "ok" and got["flags"] == ["thinking_inside_the_answer"]
    assert got["cost_usd"] == 0 and got["cost_source"] == vllm.NO_CHARGE
    other = vllm.read({**answer, "model": MODEL + "-AWQ"}, stored, None)
    assert other["status"] == "error" and "answered by model" in other["error"]
    assert vllm.read({k: v for k, v in answer.items() if k != "usage"}, stored, None)[
        "cost_usd"] is None  # fmt: skip  (no usage: the caller counts the whole limit)


# ---- the plan bounds it by requests and tokens ----------------------------------------------


def test_a_plan_bounds_such_a_lot_by_requests_and_tokens_and_shows_the_rate(conn, world):  # noqa: F811
    lot_id, paid = lot(conn), None
    with pytest.raises(approvals.NotAllowed, match="no price per request"):
        approvals.create_plan(conn, "trial", [{"lot_id": lot_id, "allocation_usd": 1}], 1)
    with pytest.raises(approvals.NotAllowed, match="whole number above zero"):
        approvals.create_plan(conn, "trial", [{"lot_id": lot_id, "token_limit": 0}], 0)
    plan_id = approvals.create_plan(conn, "trial", [{"lot_id": lot_id}], 0,
                                    note="to see it run")  # fmt: skip
    assert conn.execute("SELECT allocation_usd, request_limit, token_limit FROM plan_lot "
                        "WHERE plan_id = %s", (plan_id,)).fetchone() == (0, 3, 150)  # fmt: skip
    smaller = approvals.create_plan(conn, "trial", [{"lot_id": lot_id, "token_limit": 100}], 0)
    assert smaller != plan_id  # the limits are part of what is approved

    from tests.test_runner import lot_of

    paid = lot_of(conn, 1)
    with pytest.raises(approvals.NotAllowed, match="paid for per request"):
        approvals.create_plan(conn, "trial", [{"lot_id": paid, "request_limit": 1}], 1)

    with Hostile("ok", good=serving()) as server:
        register(conn, server)
        approvals.request_approval(conn, world, plan_id)
    card = json.dumps(world.asks[-1])
    assert "3 requests, 150 output tokens" in card and "Own hardware" in card
    # The hourly rate is one of the plan's facts. It does not take the place of the reason.
    assert {"provenance": "fresh", "text": "to see it run"} in world.asks[-1]["why"]
    assert "limits, not dollars. Advisory: $1.89/hour on pod-a" in card
    assert '"runpod_vllm"' in card or "runpod_vllm" in card


# ---- sending --------------------------------------------------------------------------------


def test_a_lot_is_sent_to_the_registered_server_after_checking_what_it_serves(conn, world, monkeypatch):  # noqa: F811
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    lot_id = lot(conn)
    approve(conn, world, [{"lot_id": lot_id}])
    with pytest.raises(approvals.NotAllowed, match="No server is registered"):
        go(lot_id)
    with Hostile("ok", good=serving()) as server:
        endpoint_id = register(conn, server, key_env="VLLM_API_KEY")
        done = go(lot_id, world)
        chats = [(h, json.loads(b)) for (_, path, b), h in zip(server.requests, server.headers,
                                                               strict=True) if path == vllm.PATH]  # fmt: skip
        asked = [path for _, path, _ in server.requests]
    assert asked[:2] == ["/v1/models", "/version"] and len(chats) == 3
    head, sent = chats[0]
    assert head["authorization"] == f"bearer {KEY}"
    assert sent["model"] == MODEL and sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["seed"] == 0 and sent["top_k"] == 20 and sent["max_tokens"] == 50
    assert (done["ok"], done["sealed"], done["cost_usd"]) == (3, True, "0")
    assert done["advisory"]["hourly_usd"] == 1.89 and "not a charge" in done["advisory"]["note"]
    row = conn.execute("SELECT cost_usd, cost_source, served_by, served_model, completion_tokens "
                       "FROM response LIMIT 1").fetchone()  # fmt: skip
    assert row == (0, vllm.NO_CHARGE, "runpod_vllm", MODEL, 5)
    seen = conn.execute("SELECT endpoint_id, legacy->'endpoint_seen' FROM run").fetchone()
    assert seen[0] == endpoint_id and seen[1]["vllm_version"] == "0.31.0"
    assert seen[1]["listing"]["root"] == "/models/qwen"
    assert KEY not in json.dumps(conn.execute("SELECT legacy FROM run").fetchall())
    assert count(conn, "SELECT status FROM plan") == "completed"


@pytest.mark.parametrize(("server_says", "why"), [
    ({"model": "Qwen/Qwen3-8B"}, "is serving Qwen/Qwen3-8B, not Qwen/Qwen3-14B"),
    ({"version": "0.32.1"}, "runs vLLM 0.32.1; the setup says 0.31.0"),
    ({"version": None}, "runs vLLM .not stated."),
])  # fmt: skip
def test_a_server_that_came_up_with_the_wrong_thing_is_sent_nothing(conn, world, server_says, why):  # noqa: F811
    lot_id = lot(conn)
    approve(conn, world, [{"lot_id": lot_id}])
    with Hostile("ok", good=serving(**server_says)) as server:
        register(conn, server, model=MODEL)
        with pytest.raises(approvals.NotAllowed, match=why):
            go(lot_id)
        assert not [1 for _, path, _ in server.requests if path == vllm.PATH]
    assert count(conn, "SELECT count(*) FROM run") == 0


def test_an_endpoint_lapses_and_only_a_person_can_register_one(conn, world):  # noqa: F811
    lot_id = lot(conn)
    approve(conn, world, [{"lot_id": lot_id}])
    long_ago = datetime.now(UTC) - timedelta(hours=25)
    with Hostile("ok", good=serving()) as server:
        endpoints.add(conn, "pod-a", "runpod_vllm", MODEL, server.url, now=long_ago)
        with pytest.raises(approvals.NotAllowed, match="or the last one has lapsed"):
            go(lot_id)
        endpoints.add(conn, "box", "home_vllm", MODEL, server.url, lasts=None)  # another host
        with pytest.raises(approvals.NotAllowed, match="No server is registered"):
            go(lot_id)
        register(conn, server)  # the pod came back at a new address
        assert endpoints.retire(conn, "pod-a") and not endpoints.pick(conn, "runpod_vllm", MODEL)
        with pytest.raises(approvals.NotAllowed, match="No server is registered"):
            go(lot_id)
    assert [e["name"] for e in endpoints.live(conn)] == ["box"]  # permanent
    with Hostile("closes_without_a_word", good=serving()) as down:
        register(conn, down)
        with pytest.raises(approvals.NotAllowed, match="did not say what it is serving"):
            go(lot_id)
    for bad in ({"url": "not an address"}, {"key_env": "sk-a-real-key"}, {"name": "Pod A"}):
        args = {"name": "pod-b", "url": "https://x.proxy.runpod.net", "key_env": None, **bad}
        with pytest.raises(ValueError):
            endpoints.add(conn, args["name"], "runpod_vllm", MODEL, args["url"],
                          key_env=args["key_env"])  # fmt: skip
    with pytest.raises(ValueError):
        endpoints.add(conn, "pod-b", "openrouter", MODEL, "https://openrouter.ai")
    # No route registers or changes an endpoint. One lists them, for reading only, and
    # says neither where a server is nor where its key is kept.
    assert {path: sorted(methods) for path, methods in app.openapi()["paths"].items()
            if "endpoint" in path.lower()} == {"/endpoints": ["get"]}  # fmt: skip


def test_the_limits_hold(conn, world):  # noqa: F811
    lot_id = lot(conn, n=4)
    plan_id = approve(conn, world, [{"lot_id": lot_id, "token_limit": 120}])  # room for two
    with Hostile("ok", good=serving(tokens=50)) as server:
        register(conn, server)
        first = go(lot_id, world)
        assert (first["state"], first["ok"], first["not_sent"]) == ("stopped_limit", 2, 2)
        assert "limit of requests or output tokens" in first["note"]
        assert world.notices[-1]["title"].endswith("stopped at its limit")
        assert go(lot_id)["requests_sent"] == 0  # still stopped
        assert count(conn, "SELECT reserved_tokens FROM run ORDER BY id LIMIT 1") == 0
        # A superseding plan with more room, approved, lets the rest go.
        bigger = approvals.create_plan(conn, "trial", [
            {"lot_id": lot_id, "request_limit": 1, "delivery": {"timeout_s": 2, "concurrency": 1}}],
            0, supersedes=plan_id)  # fmt: skip
        request_id = approvals.request_approval(conn, world, bigger)
        approvals.handle_tap(conn, tap(request_id, world.asks[-1]["content_hash"]))
        third = go(lot_id)
        assert (third["state"], third["ok"], third["not_sent"]) == ("stopped_limit", 1, 1)
        assert len([1 for _, path, _ in server.requests if path == vllm.PATH]) == 3


def test_log_probabilities_and_token_ids_are_asked_for_and_kept(conn, world):  # noqa: F811
    lp = [{"token": "She", "logprob": -0.1, "bytes": [83, 104, 101],
           "top_logprobs": [{"token": "She", "logprob": -0.1, "bytes": [83, 104, 101]},
                            {"token": "He", "logprob": -2.4, "bytes": [72, 101]}]},
          {"token": " is", "logprob": -0.02, "bytes": [32, 105, 115], "top_logprobs": []}]  # fmt: skip
    plain = serving()

    def good(path: str) -> bytes:
        body = json.loads(plain(path))
        if path == vllm.PATH:
            body["prompt_token_ids"] = [151644, 872, 198]
            body["choices"][0].update(logprobs={"content": lp}, token_ids=[7566, 374])
        return json.dumps(body).encode()

    asking = {"max_tokens": 50, "logprobs": True, "top_logprobs": 2, "return_token_ids": True}
    items = [{"item_key": "day", "messages": [{"role": "user", "content": "Describe day."}]}]
    for bad, why in (({"top_logprobs": 2}, "needs 'logprobs'"), ({"top_logprobs": 50}, "0 to 20"),
                     ({"logprobs": 1}, "true or false"),
                     ({"return_tokens_as_token_ids": True}, "may not set")):  # fmt: skip
        with pytest.raises(approvals.NotAllowed, match=why):
            submit.submit_lot(conn, "trial", "scratch", "lp", SETUP, items,
                              {"max_tokens": 50, **bad})  # fmt: skip
    lot_id = submit.submit_lot(conn, "trial", "scratch", "lp", SETUP, items, asking)["lot_id"]
    approve(conn, world, [{"lot_id": lot_id}])
    with Hostile("ok", good=good) as server:
        register(conn, server)
        assert go(lot_id)["ok"] == 1
        sent = json.loads(next(b for _, path, b in server.requests if path == vllm.PATH))
    assert (sent["logprobs"], sent["top_logprobs"], sent["return_token_ids"]) == (True, 2, True)
    kept, ids, extra = conn.execute("SELECT logprobs, token_ids, extra FROM response").fetchone()
    assert kept["v"] == 1 and kept["tokens"] == ["She", " is"]  # the compact layout
    assert captures.expand(kept) == lp  # and exactly what the server sent comes back
    assert ids == [7566, 374] and extra["prompt_token_ids"] == [151644, 872, 198]
    assert extra["flags"] == []
    # Stored once: the raw answer points at the columns.
    assert extra["raw"]["choices"][0]["logprobs"] == runner.MOVED
    assert extra["raw"]["choices"][0]["token_ids"] == runner.MOVED
    assert "151644" not in json.dumps(extra["raw"])

    # Asked for and not given is said on the response, and is still an answer.
    other = submit.submit_lot(conn, "trial", "scratch", "lp2", SETUP, [
        {"item_key": "night", "messages": [{"role": "user", "content": "Describe night."}]}],
        asking)["lot_id"]  # fmt: skip
    approve(conn, world, [{"lot_id": other}])
    with Hostile("ok", good=plain) as server:
        register(conn, server)
        assert go(other)["ok"] == 1
    assert conn.execute("SELECT extra->'flags', logprobs FROM response ORDER BY id DESC LIMIT 1"
                        ).fetchone() == (["logprobs_not_returned", "token_ids_not_returned"], None)  # fmt: skip


# ---- how much room captures may take, and where they go -------------------------------------

LP = [{"token": "She", "logprob": -0.1, "bytes": [83, 104, 101],
       "top_logprobs": [{"token": t, "logprob": -1.5, "bytes": list(t.encode())}
                        for t in ("She", "He", "It")]}] * 40  # fmt: skip


def capturing(path_text="She " * 40):
    plain = serving(tokens=40)

    def good(path: str) -> bytes:
        body = json.loads(plain(path))
        if path == vllm.PATH:
            body["prompt_token_ids"] = [1, 2, 3]
            body["choices"][0].update(logprobs={"content": LP}, token_ids=list(range(40)))
        return json.dumps(body).encode()
    return good


def capture_lot(conn, order, n=3, top=3, limit=40):  # noqa: F811
    items = [{"item_key": f"n{i}", "messages": [{"role": "user", "content": f"Describe {i}."}]}
             for i in range(n)]  # fmt: skip
    params = {"max_tokens": limit, "logprobs": True, "top_logprobs": top, "return_token_ids": True}
    return submit.submit_lot(conn, "trial", "scratch", order, SETUP, items, params)["lot_id"]


def test_the_layout_gives_back_exactly_what_was_sent_and_is_smaller():
    odd = [{"token": "\ufffd", "logprob": -3.0, "bytes": [240, 159], "top_logprobs": [
               {"token": "\ufffd", "logprob": -3.0, "bytes": [240, 159]}, {"token": "a", "logprob": -4.0}]},
           {"token": "b", "logprob": -0.5}, {"token": "c", "logprob": -0.1, "bytes": [99]}]  # fmt: skip
    for sent in (LP, odd, [{"token": "a", "logprob": 0, "new_field": 1}], [{"token": "a"}]):
        assert captures.expand(captures.compact(sent)) == sent
    assert captures.expand(LP) == LP  # a row from before the layout existed
    as_sent, kept = len(json.dumps(LP)), len(json.dumps(captures.compact(LP)))
    assert kept * 2 < as_sent
    assert kept <= captures.per_request({"logprobs": True, "top_logprobs": 3}, 40)  # an upper bound


def test_room_for_captures_is_part_of_the_plan(conn, world, monkeypatch, tmp_path):  # noqa: F811
    lot_id = capture_lot(conn, "lp")
    worst = 3 * captures.per_request({"logprobs": True, "top_logprobs": 3,
                                      "return_token_ids": True}, 40, 0)  # fmt: skip
    plan_id = approvals.create_plan(conn, "trial", [{"lot_id": lot_id}], 0)
    store, limit = conn.execute("SELECT capture_store, storage_limit FROM plan_lot "
                                "WHERE plan_id = %s", (plan_id,)).fetchone()  # fmt: skip
    assert store == "database" and worst <= limit <= worst * 2  # the default: all of it
    assert approvals.create_plan(conn, "trial", [
        {"lot_id": lot_id, "storage_limit_bytes": 5000}], 0) != plan_id  # part of what is approved
    approvals.request_approval(conn, world, plan_id)
    card = json.dumps(world.asks[-1])
    assert "Stored captures" in card and "in the database" in card
    assert "alternatives per token: 3" in card

    # Above the threshold the plan has to say how much room.
    monkeypatch.setattr(captures, "ASK_ABOVE", 1000)
    with pytest.raises(approvals.NotAllowed, match="must say how much room.*storage_limit_bytes"):
        approvals.create_plan(conn, "trial", [{"lot_id": lot_id, "delivery": {"retries": 1}}], 0)
    assert approvals.create_plan(conn, "trial", [
        {"lot_id": lot_id, "storage_limit_bytes": 9000, "delivery": {"retries": 1}}], 0)
    # What will not fit is refused: at most half of what is free.
    # (The plan already waiting for an answer has been promised its room; that comes off.)
    promised = captures.committed_bytes(conn, "database")
    assert promised > 0
    monkeypatch.setattr(captures, "free_bytes", lambda conn, store: 10_000 + promised)
    with pytest.raises(approvals.NotAllowed, match="has 10.0 KB free once.*at most half"):
        approvals.create_plan(conn, "trial", [{"lot_id": lot_id, "storage_limit_bytes": 6000}], 0)
    assert approvals.create_plan(conn, "trial", [{"lot_id": lot_id, "storage_limit_bytes": 4000}], 0)
    monkeypatch.undo()
    # Files need somewhere to go, and a lot with nothing to keep takes neither setting.
    monkeypatch.delenv("BELT_CAPTURE_DIR", raising=False)
    with pytest.raises(approvals.NotAllowed, match="needs BELT_CAPTURE_DIR"):
        approvals.create_plan(conn, "trial", [{"lot_id": lot_id, "store_captures": "files"}], 0)
    with pytest.raises(approvals.NotAllowed, match="nothing to store"):
        approvals.create_plan(conn, "trial", [{"lot_id": lot(conn), "storage_limit_bytes": 5}], 0)


def test_the_storage_limit_holds(conn, world, tmp_path):  # noqa: F811
    lot_id = capture_lot(conn, "lp", n=4)
    each = captures.per_request({"logprobs": True, "top_logprobs": 3, "return_token_ids": True},
                                40, vllm.input_tokens_at_most(
                                    {"messages": [{"role": "user", "content": "Describe 0."}]}))  # fmt: skip
    # Room is set aside at the most an answer could take, and what it really took is
    # counted afterwards. This limit has room to set aside one answer, then not another.
    approve(conn, world, [{"lot_id": lot_id, "storage_limit_bytes": each}])
    with Hostile("ok", good=capturing()) as server:
        register(conn, server)
        done = go(lot_id, world)
    assert (done["state"], done["ok"], done["not_sent"]) == ("stopped_storage", 1, 3)
    assert "room this lot was approved to take" in done["note"]
    stored, reserved = conn.execute("SELECT stored_bytes, reserved_bytes FROM run").fetchone()
    assert 0 < stored <= each and reserved == 0
    # Left out of a snapshot unless asked for.
    for with_captures, expected in ((False, False), (True, True)):
        snapshot.take(conn, "trial", tmp_path, with_captures=with_captures)
        with sqlite3.connect(tmp_path / "trial.sqlite") as lite:
            columns = {r[1] for r in lite.execute("PRAGMA table_info(response)")}
        assert ("logprobs" in columns) is expected


def test_captures_can_go_to_files_and_be_read_back(conn, world, monkeypatch, tmp_path):  # noqa: F811
    from fastapi.testclient import TestClient

    from belt import clients

    monkeypatch.setenv("BELT_CAPTURE_DIR", str(tmp_path))
    monkeypatch.setattr(captures, "PART_BYTES", 2500)  # small parts, to see one roll over
    lot_id = capture_lot(conn, "lp", n=3)
    plan_id = approve(conn, world, [{"lot_id": lot_id, "store_captures": "files"}])
    assert "in files" in json.dumps(world.asks[-1])
    with Hostile("ok", good=capturing()) as server:
        register(conn, server)
        assert go(lot_id, world)["ok"] == 3
    rows = conn.execute("SELECT id, logprobs, token_ids, extra FROM response ORDER BY id").fetchall()
    assert all(r[1] is None and r[2] is None for r in rows)  # not in the database
    assert "prompt_token_ids" not in rows[0][3]
    pointers = [r[3]["captured"] for r in rows]
    assert pointers[0] == {"file": f"trial/lot-{lot_id}/run-1/part-0001.jsonl.gz", "line": 1}
    assert len({p["file"] for p in pointers}) > 1  # rolled over to a second part
    # Each part is an artifact of the lot, with its hash.
    parts = sorted(tmp_path.rglob("part-*.jsonl.gz"))
    kept = conn.execute(
        "SELECT a.sha256, a.bytes, loc.uri, k.lot_id FROM artifact a JOIN artifact_location loc "
        "ON loc.artifact_id = a.id JOIN artifact_link k ON k.artifact_id = a.id ORDER BY loc.uri"
    ).fetchall()
    assert len(kept) == len(parts) and {k[3] for k in kept} == {lot_id}
    assert kept[0][0] == hashlib.sha256(parts[0].read_bytes()).hexdigest()
    assert kept[0][2] == "capture://" + pointers[0]["file"]
    # Read back as the server sent them, by function and by route.
    got = captures.read(conn, rows[2][0])
    assert got["kept_in"] == "files" and got["logprobs"] == LP
    assert got["token_ids"] == list(range(40)) and got["prompt_token_ids"] == [1, 2, 3]
    token = clients.add(conn, "reader", False, "trial")
    conn.commit()
    with TestClient(app) as http:
        seen = http.get(f"/responses/{rows[0][0]}/captures",
                        headers={"Authorization": f"Bearer {token}"})  # fmt: skip
        assert seen.status_code == 200 and seen.json()["logprobs"] == LP
        assert http.get("/responses/999999/captures",
                        headers={"Authorization": f"Bearer {token}"}).status_code == 404  # fmt: skip
    # A file a stopped belt never recorded is picked up later.
    conn.execute("DELETE FROM artifact_link; DELETE FROM artifact_location; DELETE FROM artifact")
    conn.commit()
    assert captures.register_orphans(conn) == len(parts)
    assert captures.register_orphans(conn) == 0
    assert count(conn, "SELECT status FROM plan WHERE id = %s", plan_id) == "completed"


def test_room_held_for_a_lost_request_is_given_back(conn, world):  # noqa: F811
    """A request that was out when belt stopped brought no log probabilities back, so
    the room held for them is free again; the tokens and money are still counted."""
    lot_id = capture_lot(conn, "lp", n=1)
    plan_id = approve(conn, world, [{"lot_id": lot_id}])
    request_id = count(conn, "SELECT request_id FROM lot_item WHERE lot_id = %s", lot_id)
    run_id = conn.execute(
        "INSERT INTO run (lot_id, plan_id, mode, state, started_at, reserved_tokens, "
        "reserved_bytes) VALUES (%s, %s, 'sync', 'running', now(), 40, 7000) RETURNING id",
        (lot_id, plan_id)).fetchone()[0]  # fmt: skip
    conn.execute("INSERT INTO in_flight (run_id, request_id, worst_usd, tokens, nbytes) "
                 "VALUES (%s, %s, 0, 40, 7000)", (run_id, request_id))  # fmt: skip
    assert runner._write_off(conn, run_id) == 1
    conn.commit()
    assert conn.execute("SELECT reserved_bytes, reserved_tokens, stored_bytes FROM run "
                        "WHERE id = %s", (run_id,)).fetchone() == (0, 0, 0)  # fmt: skip
    assert count(conn, "SELECT extra->'flags' FROM response") == ["belt_stopped"]


# ---- a second copy of capture files ---------------------------------------------------------


def files_run(conn, world, monkeypatch, tmp_path):  # noqa: F811
    """A lot whose captures went to files: returns (capture dir, the parts, response ids)."""
    root = tmp_path / "captures"
    monkeypatch.setenv("BELT_CAPTURE_DIR", str(root))
    monkeypatch.setattr(captures, "PART_BYTES", 2500)
    lot_id = capture_lot(conn, "lp", n=3)
    approve(conn, world, [{"lot_id": lot_id, "store_captures": "files"}])
    with Hostile("ok", good=capturing()) as server:
        register(conn, server)
        assert go(lot_id, world)["ok"] == 3
    ids = [r[0] for r in conn.execute("SELECT id FROM response ORDER BY id").fetchall()]
    return root, sorted(root.rglob("part-*.jsonl.gz")), ids


def test_capture_files_are_copied_checked_and_brought_back(conn, world, monkeypatch, tmp_path):  # noqa: F811
    root, parts, ids = files_run(conn, world, monkeypatch, tmp_path)
    assert captures.status(conn)["only_copy"] == len(parts) >= 2
    assert captures.backup(conn)["note"].startswith("no capture directory or no destination")

    second = tmp_path / "second-disk"
    monkeypatch.setenv("BELT_CAPTURE_BACKUP", str(second))
    done = captures.backup(conn)
    assert done == {"copied": len(parts), "failed": []}
    assert captures.backup(conn)["copied"] == 0  # nothing left to do
    relative = parts[0].relative_to(root)
    assert (second / relative).read_bytes() == parts[0].read_bytes()
    said = captures.status(conn)
    assert (said["with_a_checked_copy"], said["only_copy"]) == (len(parts), 0)
    assert count(conn, "SELECT count(*) FROM artifact_location WHERE uri LIKE 'backup:%%' "
                       "AND verified_at IS NOT NULL") == len(parts)  # fmt: skip

    # The capture directory loses a file: reading brings it back from the copy.
    parts[0].unlink()
    assert captures.read(conn, ids[0])["logprobs"] == LP and parts[0].is_file()
    # A copy that has rotted is not used, and the reader is told.
    parts[0].unlink()
    (second / relative).write_bytes(b"not what was copied")
    with pytest.raises(FileNotFoundError, match="has no usable copy"):
        captures.read(conn, ids[0])
    assert not list(root.rglob("*.restoring"))


def test_a_copy_that_does_not_read_back_right_is_not_recorded(conn, world, monkeypatch, tmp_path):  # noqa: F811
    root, parts, _ = files_run(conn, world, monkeypatch, tmp_path)
    # A stand-in for rclone: "copies" to a folder, and can be told to corrupt what it copies.
    remote, tool = tmp_path / "remote", tmp_path / "bin" / "rclone"
    tool.parent.mkdir()
    tool.write_text(f"""#!/bin/sh
shift 2  # --cache-dir DIR
cmd=$1; shift
case $cmd in
  copyto) [ "$1" = "--immutable" ] && shift
          dst={remote}/${{2#fake:}}; mkdir -p "$(dirname "$dst")"
          if [ -n "$RCLONE_FAKE_CORRUPT" ]; then echo broken > "$dst"; else cp "$1" "$dst"; fi ;;
  hashsum) f={remote}/${{3#fake:}}; printf '%s  %s\\n' "$(shasum -a 256 "$f" | cut -d' ' -f1)" x ;;
  *) echo "unknown $cmd" >&2; exit 2 ;;
esac
""")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tool.parent}:{__import__('os').environ['PATH']}")
    monkeypatch.setenv("BELT_CAPTURE_BACKUP", "fake:belt-captures")
    monkeypatch.setenv("RCLONE_FAKE_CORRUPT", "1")
    bad = captures.backup(conn)
    assert bad["copied"] == 0 and len(bad["failed"]) == len(parts)
    assert "reads back as" in bad["failed"][0]["why"]
    assert captures.status(conn)["with_a_checked_copy"] == 0  # nothing claimed

    monkeypatch.delenv("RCLONE_FAKE_CORRUPT")
    assert captures.backup(conn) == {"copied": len(parts), "failed": []}
    kept = count(conn, "SELECT uri FROM artifact_location WHERE uri LIKE 'backup:%%' ORDER BY id LIMIT 1")
    assert kept == "backup:fake:belt-captures/" + str(parts[0].relative_to(root))
    assert captures.main(["status"]) == 0 and captures.main(["nonsense"]) == 1
    # With no rclone at all, it says so and claims nothing.
    monkeypatch.setenv("PATH", "/nonexistent")
    monkeypatch.setenv("BELT_CAPTURE_BACKUP", "other:place")
    assert "rclone is not installed" in captures.backup(conn)["failed"][0]["why"]


def test_a_full_volume_gives_up_only_files_that_are_copied_finished_and_idle(conn, world, monkeypatch, tmp_path):  # noqa: F811
    _, parts, ids = files_run(conn, world, monkeypatch, tmp_path)
    full = lambda: 0.9
    old = __import__("time").time() + 30 * 86400  # as if a month had passed
    # Full, but nothing is copied: nothing may go.
    assert captures.make_room(conn, fullness=full, now=old) == {
        "removed": 0, "freed_bytes": 0, "still_too_full": True}  # fmt: skip
    first, second = tmp_path / "one", tmp_path / "two"
    monkeypatch.setenv("BELT_CAPTURE_BACKUP", f"{first}, {second}")
    assert captures.backup(conn)["copied"] == len(parts) * 2  # a copy in each place
    # Copied, but written moments ago: still in use.
    assert captures.make_room(conn, fullness=full)["removed"] == 0
    # Not full: nothing goes, however old.
    assert captures.make_room(conn, fullness=lambda: 0.5, now=old)["removed"] == 0
    # Two copies are asked for and one place has lost its copy: stays.
    monkeypatch.setattr(captures, "COPIES_NEEDED", 2)
    conn.execute("UPDATE artifact_location SET gone_at = now() WHERE uri LIKE %s",
                 (f"backup:{second}%",))  # fmt: skip
    conn.commit()
    assert captures.make_room(conn, fullness=full, now=old)["removed"] == 0
    monkeypatch.setattr(captures, "COPIES_NEEDED", 1)

    # Full, copied, finished and idle: the oldest go until there is room.
    left = iter([0.9, 0.9, 0.6])
    done = captures.make_room(conn, fullness=lambda: next(left, 0.6), now=old)
    assert done["removed"] == 1 and done["freed_bytes"] > 0 and not done["still_too_full"]
    assert not parts[0].exists() and parts[1].exists()
    said = captures.status(conn)
    assert said["kept_here"] == len(parts) - 1 and said["only_copy"] == 0
    # Reading it brings it back, and it then counts as in use again.
    assert captures.read(conn, ids[0])["logprobs"] == LP and parts[0].exists()
    assert captures.status(conn)["kept_here"] == len(parts)
    assert captures.make_room(conn, fullness=full)["removed"] == 0
    assert captures.main(["make-room"]) == 0


def test_a_lot_still_being_worked_on_keeps_its_files(conn, world, monkeypatch, tmp_path):  # noqa: F811
    root = tmp_path / "captures"
    monkeypatch.setenv("BELT_CAPTURE_DIR", str(root))
    monkeypatch.setenv("BELT_CAPTURE_BACKUP", str(tmp_path / "one"))
    lot_id = capture_lot(conn, "lp", n=3)
    each = captures.per_request({"logprobs": True, "top_logprobs": 3, "return_token_ids": True},
                                40, vllm.input_tokens_at_most(
                                    {"messages": [{"role": "user", "content": "Describe 0."}]}))  # fmt: skip
    approve(conn, world, [{"lot_id": lot_id, "store_captures": "files",
                           "storage_limit_bytes": each}])  # fmt: skip
    with Hostile("ok", good=capturing()) as server:
        register(conn, server)
        assert go(lot_id, world)["state"] == "stopped_storage"  # one answered; not sealed
    assert captures.backup(conn)["copied"] == 1
    old = __import__("time").time() + 30 * 86400
    assert captures.make_room(conn, fullness=lambda: 0.9, now=old)["removed"] == 0


def test_an_answer_is_never_lost_because_its_capture_file_could_not_be_written(conn, world, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("BELT_CAPTURE_DIR", str(tmp_path / "captures"))
    lot_id = capture_lot(conn, "lp", n=4)
    approve(conn, world, [{"lot_id": lot_id, "store_captures": "files"}])
    real, calls = captures.Writer.write, []

    def full_after_one(self, *args):
        calls.append(1)
        if len(calls) > 1:
            raise OSError(28, "No space left on device")
        return real(self, *args)

    monkeypatch.setattr(captures.Writer, "write", full_after_one)
    with Hostile("ok", good=capturing()) as server:
        register(conn, server)
        done = go(lot_id, world)
        sent = len([1 for _, path, _ in server.requests if path == vllm.PATH])
    # The one in flight when the disk filled is kept; nothing more was sent.
    assert (done["state"], done["ok"], done["error"], done["not_sent"]) == (
        "stopped_capture_files", 2, 0, 2) and sent == 2  # fmt: skip
    assert "could not be written" in done["note"]
    assert world.notices[-1]["title"].endswith("stopped at its limit")
    first, second = conn.execute(
        "SELECT response_text, logprobs, token_ids, extra FROM response ORDER BY id").fetchall()
    assert first[1] is None and first[3]["captured"]["line"] == 1  # in its file
    assert second[0] and captures.expand(second[1]) == LP and second[2] == list(range(40))
    assert second[3]["flags"] == ["captures_kept_in_database"]
    assert second[3]["prompt_token_ids"] == [1, 2, 3] and "captured" not in second[3]
    assert captures.read(conn, count(conn, "SELECT max(id) FROM response"))["kept_in"] == "database"
    assert count(conn, "SELECT count(*) FROM in_flight") == 0


def test_two_plans_are_not_promised_the_same_room(conn, world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(captures, "free_bytes", lambda conn, store: 20_000)
    a, b = capture_lot(conn, "lp-a", n=1), capture_lot(conn, "lp-b", n=1)
    # Each alone fits in half of what is free. Both in one plan do not.
    with pytest.raises(approvals.NotAllowed, match="promised to other lots"):
        approvals.create_plan(conn, "trial", [{"lot_id": a, "storage_limit_bytes": 8000},
                                              {"lot_id": b, "storage_limit_bytes": 8000}], 0)  # fmt: skip
    approve(conn, world, [{"lot_id": a, "storage_limit_bytes": 8000}])
    assert captures.committed_bytes(conn, "database") == 8000
    # Nor does a second plan, once the first has been approved.
    with pytest.raises(approvals.NotAllowed, match=r"12\.0 KB free once the 8\.0 KB promised"):
        approvals.create_plan(conn, "trial", [{"lot_id": b, "storage_limit_bytes": 8000}], 0)
    assert approvals.create_plan(conn, "trial", [{"lot_id": b, "storage_limit_bytes": 5000}], 0)
    # What a lot has stored comes off its promise, and a finished plan promises nothing.
    with Hostile("ok", good=capturing()) as server:
        register(conn, server)
        go(a, world)
    assert captures.committed_bytes(conn, "database") == 0
    assert count(conn, "SELECT status FROM plan ORDER BY id LIMIT 1") == "completed"


def test_close_to_full_a_sealed_lot_gives_up_its_files_sooner_and_a_person_can_clear_it(conn, world, monkeypatch, tmp_path):  # noqa: F811
    root, parts, ids = files_run(conn, world, monkeypatch, tmp_path)
    monkeypatch.setenv("BELT_CAPTURE_BACKUP", str(tmp_path / "one"))
    captures.backup(conn)
    in_two_days = __import__("time").time() + 2 * 86400
    # Two days old: kept at 80% full, given up at 95%.
    assert captures.make_room(conn, fullness=lambda: 0.8, now=in_two_days)["removed"] == 0
    levels = iter([0.95, 0.95, 0.6])
    assert captures.make_room(conn, fullness=lambda: next(levels, 0.6), now=in_two_days)["removed"] == 1
    # A person asking for the volume to be cleared: everything sealed and copied goes,
    # however empty the volume and however new the file.
    done = captures.make_room(conn, fullness=lambda: 0.1, everything=True)
    assert done["removed"] == len(parts) - 1 and not any(p.exists() for p in parts)
    assert captures.status(conn)["kept_here"] == 0
    assert captures.read(conn, ids[-1])["logprobs"] == LP  # and still comes back when read
    assert 0 < captures.volume_fullness(root) < 1 and captures.volume_fullness(tmp_path / "x") is None
    assert captures.main(["make-room", "--all-sealed"]) == 0


def test_a_lot_on_your_own_hardware_is_sent_many_at_a_time_unless_the_plan_says(conn, world):  # noqa: F811
    from tests.test_runner import lot_of

    gpu, paid = lot(conn, order="gpu"), lot_of(conn, 2)
    plan_id = approvals.create_plan(conn, "trial", [{"lot_id": gpu}, {"lot_id": paid}], 5)
    sent = dict(conn.execute("SELECT lot_id, (delivery->>'concurrency')::int FROM plan_lot "
                             "WHERE plan_id = %s", (plan_id,)).fetchall())  # fmt: skip
    assert sent == {gpu: 32, paid: 4}
    approvals.request_approval(conn, world, plan_id)
    card = json.dumps(world.asks[-1])
    assert "32 at a time" in card and "the default on your own hardware" in card
    # The plan can still say otherwise, either way, and the limit is higher than it was.
    other = approvals.create_plan(conn, "trial", [
        {"lot_id": gpu, "delivery": {"concurrency": 2}},
        {"lot_id": paid, "delivery": {"concurrency": 64}}], 5)  # fmt: skip
    assert other != plan_id
    with pytest.raises(approvals.NotAllowed, match="from 1 to 128"):
        approvals.create_plan(conn, "trial", [{"lot_id": gpu, "delivery": {"concurrency": 500}}], 5)


# ---- a bare prompt for a base model ---------------------------------------------------------

BASE = "allenai/OLMo-2-1124-7B"
BASE_SETUP = {"api_provider": "modal_vllm", "model": BASE, "precision": "bf16",
              "backend": "vllm 0.31.0", "sampling": {"temperature": 1.0}}  # fmt: skip
PROMPT = "Poems about winter\n\n1.\nThe frost "  # ends in a space on purpose


def continuing(text=" came early to the field"):
    chat = serving(model=BASE)

    def good(path: str) -> bytes:
        if path != vllm.PROMPT_PATH:
            return chat(path)
        return json.dumps({
            "id": "cmpl-1", "object": "text_completion", "model": BASE,
            "choices": [{"index": 0, "finish_reason": "length", "text": text}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 6, "total_tokens": 15},
        }).encode()  # fmt: skip
    return good


def poems(conn, n=3, setup=BASE_SETUP, params=None, **item):  # noqa: F811
    items = [{"item_key": "winter", "sample_index": i, "prompt": PROMPT, **item} for i in range(n)]
    return submit.submit_lot(conn, "trial", "scratch", "poems", setup, items,
                             params or {"max_tokens": 60, "stop": ["\n\n2."]})["lot_id"]  # fmt: skip


def test_a_bare_prompt_is_sent_as_it_is_and_its_continuation_kept(conn, world):  # noqa: F811
    lot_id = poems(conn)
    approve(conn, world, [{"lot_id": lot_id}])
    with Hostile("ok", good=continuing()) as server:
        endpoints.add(conn, "olmo", "modal_vllm", BASE, server.url)
        done = go(lot_id, world)
        sent = [json.loads(b) for _, path, b in server.requests if path == vllm.PROMPT_PATH]
        assert not [1 for _, path, _ in server.requests if path == vllm.PATH]
    assert len(sent) == 3 and (done["ok"], done["sealed"]) == (3, True)
    assert sent[0]["prompt"] == PROMPT and "messages" not in sent[0]
    assert "chat_template_kwargs" not in sent[0]
    assert sent[0]["model"] == BASE and sent[0]["max_tokens"] == 60 and sent[0]["stop"] == ["\n\n2."]
    assert sent[0]["temperature"] == 1.0
    rows = conn.execute("SELECT r.response_text, r.finish_reason, r.extra->'flags', q.body FROM response r "
                        "JOIN request q ON q.id = r.request_id").fetchall()  # fmt: skip
    # Leading and trailing spaces are part of the text on both sides.
    assert {r[0] for r in rows} == {" came early to the field"} and rows[0][3] == {"prompt": PROMPT}
    assert rows[0][1] == "length" and "truncated" in rows[0][2]
    assert count(conn, "SELECT count(DISTINCT request_hash) FROM request") == 3


def test_a_bare_prompt_goes_only_where_it_can_and_asks_only_for_what_is_kept(conn, world):  # noqa: F811
    for setup, why in (
        ({"api_provider": "openrouter", "model": "vendor/model"}, "only to a vLLM server"),
        ({"api_provider": "anthropic", "model": "claude-haiku-5-5"}, "only to a vLLM server"),
    ):
        with pytest.raises(submit.NotAllowed, match=why):
            poems(conn, setup=setup)
    with pytest.raises(submit.NotAllowed, match="both 'messages' and 'prompt'"):
        poems(conn, messages=[{"role": "user", "content": "Hi"}])
    for bad in ("", 7, None):
        with pytest.raises(submit.NotAllowed, match="'prompt' is text"):
            submit.submit_lot(conn, "trial", "scratch", "poems", BASE_SETUP,
                              [{"item_key": "a", "prompt": bad}], {"max_tokens": 5})  # fmt: skip
    # A chat lot and a prompt lot on the same server each go to their own door.
    assert vllm.path({"messages": []}) == vllm.PATH
    assert vllm.input_tokens_at_most({"prompt": "abcd"}) == 2 + 8


def _spoken(tokens, values, tops, ids, prompt_ids, text=None):
    """A completions answer with log probabilities and token ids, as vLLM 0.36 gives them."""
    offsets, at = [], 0
    for t in tokens:
        offsets.append(at)
        at += len(t)
    return {
        "id": "cmpl-2", "object": "text_completion", "model": BASE,
        "choices": [{"index": 0, "finish_reason": "stop", "text": text or "".join(tokens),
                     "logprobs": {"text_offset": offsets, "token_logprobs": values,
                                  "tokens": tokens, "top_logprobs": tops},
                     "token_ids": ids, "prompt_token_ids": prompt_ids}],
        "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(ids),
                  "total_tokens": len(prompt_ids) + len(ids)},
    }  # fmt: skip


# The chosen token comes first; at the second position it is not among the two likeliest.
TOKENS, VALUES = [" came", " late"], [-0.4, -5.5]
TOPS = [{" came": -0.4, " fell": -1.9}, {" late": -5.5, " early": -0.2, " soon": -2.5}]
IDS, PROMPT_IDS = [2643, 3389], [100257, 47, 78, 12116]


def test_a_bare_prompt_keeps_log_probabilities_and_token_ids_in_the_one_shape(conn, world):  # noqa: F811
    chat = serving(model=BASE)
    answer = json.dumps(_spoken(TOKENS, VALUES, TOPS, IDS, PROMPT_IDS)).encode()
    lot_id = poems(conn, n=1, params={"max_tokens": 60, "logprobs": True, "top_logprobs": 2,
                                      "return_token_ids": True})  # fmt: skip
    approve(conn, world, [{"lot_id": lot_id}])
    with Hostile("ok", good=lambda path: answer if path == vllm.PROMPT_PATH else chat(path)) as server:
        endpoints.add(conn, "olmo", "modal_vllm", BASE, server.url)
        done = go(lot_id, world)
        sent = json.loads(next(b for _, path, b in server.requests if path == vllm.PROMPT_PATH))
    assert done["ok"] == 1
    # One number at that door: how many alternatives. The chat pair is not sent.
    assert sent["logprobs"] == 2 and "top_logprobs" not in sent and sent["return_token_ids"] is True
    stored, ids, extra = conn.execute("SELECT logprobs, token_ids, extra FROM response").fetchone()
    assert ids == IDS and extra["prompt_token_ids"] == PROMPT_IDS and extra["flags"] == []
    # Read back in the chat shape: alternatives by likelihood, as many as were asked for.
    assert captures.expand(stored) == [
        {"token": " came", "logprob": -0.4, "top_logprobs": [
            {"token": " came", "logprob": -0.4}, {"token": " fell", "logprob": -1.9}]},
        {"token": " late", "logprob": -5.5, "top_logprobs": [
            {"token": " early", "logprob": -0.2}, {"token": " soon", "logprob": -2.5}]},
    ]  # fmt: skip
    assert stored["no_bytes"] == "all"  # said once, not once per token
    # Not kept twice.
    first = extra["raw"]["choices"][0]
    assert first["logprobs"] == runner.MOVED and first["token_ids"] == runner.MOVED
    assert first["prompt_token_ids"] != PROMPT_IDS and first["text"] == " came late"


def test_a_bare_prompt_asking_for_no_alternatives_keeps_none():
    stored = {"route_model_id": BASE, "api_provider": "modal_vllm"}
    sent = vllm.build(stored, {"prompt": PROMPT}, {"max_tokens": 9, "logprobs": True}, None)
    assert sent["logprobs"] == 1  # that door will not take zero
    got = vllm.read(_spoken(TOKENS, VALUES, TOPS, IDS, PROMPT_IDS), stored, None, top=0)
    assert [e["top_logprobs"] for e in got["logprobs"]] == [[], []]
    assert [e["logprob"] for e in got["logprobs"]] == VALUES
    plain = vllm.build(stored, {"prompt": PROMPT}, {"max_tokens": 9}, None)
    assert "logprobs" not in plain
    # A shape belt does not know is not guessed at: the answer is kept, flagged by the runner.
    odd = _spoken(TOKENS, VALUES[:1], TOPS, IDS, PROMPT_IDS)
    got = vllm.read(odd, stored, None, top=2)
    assert got["status"] == "ok" and "logprobs" not in got and got["token_ids"] == IDS


# ---- seeds belt draws -----------------------------------------------------------------------


def test_one_base_gives_every_request_its_own_seed_and_the_same_ones_again(conn, world):  # noqa: F811
    items = [{"item_key": k, "sample_index": i, "prompt": PROMPT} for k in ("winter", "spring")
             for i in range(36)]  # fmt: skip
    drawn = lambda order, base: submit.submit_lot(
        conn, "trial", "scratch", order, BASE_SETUP, items, {"max_tokens": 60}, seed_base=base)
    first = drawn("seeded", 20261231)
    rows = conn.execute(
        "SELECT li.item_key, li.sample_index, q.seed FROM lot_item li JOIN request q "
        "ON q.id = li.request_id WHERE li.lot_id = %s", (first["lot_id"],)).fetchall()  # fmt: skip
    assert len(rows) == 72 and all(0 <= seed < 2**31 for _, _, seed in rows)
    assert all(seed == submit.seed_for(20261231, key, i) for key, i, seed in rows)
    for key in ("winter", "spring"):  # no two samples of one item share a seed
        assert len({seed for k, _, seed in rows if k == key}) == 36
    assert count(conn, "SELECT seed_base FROM lot WHERE id = %s", first["lot_id"]) == 20261231
    # The same base again is the same lot; another base is another lot with other seeds.
    assert drawn("seeded", 20261231)["lot_id"] == first["lot_id"]
    other = drawn("seeded", 7)
    assert other["lot_id"] != first["lot_id"]
    assert submit.seed_for(7, "winter", 0) != submit.seed_for(20261231, "winter", 0)
    # The seed is what is sent.
    approve(conn, world, [{"lot_id": first["lot_id"]}])
    with Hostile("ok", good=continuing()) as server:
        endpoints.add(conn, "olmo", "modal_vllm", BASE, server.url)
        go(first["lot_id"], world)
        sent = {json.loads(b)["seed"] for _, path, b in server.requests if path == vllm.PROMPT_PATH}
    assert sent == {seed for _, _, seed in rows}


def test_a_base_is_refused_where_it_cannot_mean_anything(conn, world):  # noqa: F811
    one = [{"item_key": "a", "prompt": PROMPT}]
    with pytest.raises(submit.NotAllowed, match="Give one or the other"):
        submit.submit_lot(conn, "trial", "scratch", "s", BASE_SETUP, [{**one[0], "seed": 4}],
                          {"max_tokens": 5}, seed_base=1)  # fmt: skip
    with pytest.raises(submit.NotAllowed, match="takes no seed"):
        submit.submit_lot(conn, "trial", "scratch", "s", {"api_provider": "anthropic",
                          "model": "claude-haiku-5-5"}, [{"item_key": "a", "messages": [
                              {"role": "user", "content": "Hi"}]}], {"max_tokens": 5}, seed_base=1)  # fmt: skip
    for bad in (-1, 2**63, 1.5, "7", True):
        with pytest.raises(submit.NotAllowed, match="'seed_base' is a whole number"):
            submit.submit_lot(conn, "trial", "scratch", "s", BASE_SETUP, one, {"max_tokens": 5},
                              seed_base=bad)  # fmt: skip
