"""Sending to a vLLM server the researcher runs or rents."""

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from belt import approvals, endpoints, runner, submit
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
    plan_id = approvals.create_plan(conn, "trial", [{"lot_id": lot_id}], 0)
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
    # No route registers, lists or changes an endpoint.
    assert not [path for path in app.openapi()["paths"] if "endpoint" in path.lower()]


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
