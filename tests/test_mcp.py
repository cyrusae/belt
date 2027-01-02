"""The MCP wrapper: the same routes, the same refusals, and nothing that approves."""

import asyncio
import json

import httpx2 as httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from belt import api, clients, mcp_server, runner
from belt.app import app
from tests.hostile import MODEL, SECRET, Hostile, provider_good
from tests.test_import_harness import conn  # noqa: F401
from tests.test_runner import PARAMS, SETUP, items, world  # noqa: F401


def call(name, **arguments):
    result = asyncio.run(mcp_server.server.call_tool(name, arguments))
    assert not result.is_error
    return json.loads(result.content[0].text)


@pytest.fixture
def wired(conn, world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(mcp_server, "_transport", httpx.ASGITransport(app=app))
    monkeypatch.setenv("BELT_URL", "http://belt.test")
    monkeypatch.setenv("BELT_TOKEN", clients.add(conn, "agent", True, "trial"))
    app.dependency_overrides[api.get_bot] = lambda: world
    yield world
    app.dependency_overrides.clear()


def test_no_tool_approves_and_every_tool_says_what_it_does():
    tools = asyncio.run(mcp_server.server.list_tools())
    names = {t.name for t in tools}
    assert not [n for n in names if "approve" in n or n.startswith(("grant", "register", "tap"))]
    assert {"submit_lot", "create_plan", "request_approval", "run_lot", "lot_stats"} <= names
    assert all(t.description and len(t.description) > 40 for t in tools)
    # Every HTTP route an agent may call has a tool, except the bot's tap delivery.
    routes = {(m, path) for path, methods in app.openapi()["paths"].items() for m in methods}
    not_for_agents = {("get", "/"), ("get", "/healthz"), ("post", "/approvals/taps")}
    # One tool has no route: the guide, which is a page the tools carry with them.
    assert len(names - {"guide"}) == len(routes - not_for_agents)


def test_an_agent_goes_from_lot_to_answers_through_tools(conn, wired):  # noqa: F811
    from belt import approvals
    from tests.test_approvals import tap

    lot = call("submit_lot", project="trial", protocol="scratch", order="ratings", setup=SETUP,
               items=items(3), params=PARAMS)  # fmt: skip
    assert call("estimate", lot_id=lot["lot_id"])["to_send"] == 3
    with pytest.raises(ToolError, match="only a person can approve"):
        call("run_lot", lot_id=lot["lot_id"])
    plan = call("create_plan", project="trial", ceiling_usd="1", note="trying the tools",
                lots=[{"lot_id": lot["lot_id"], "delivery": {"timeout_s": 2}}])  # fmt: skip
    assert call("request_approval", plan_id=plan["plan_id"])["status"] == "pending"
    assert "waiting or was refused" in call("may_start", lot_id=lot["lot_id"])["reason"]
    approvals.handle_tap(conn, tap(wired.asks[-1]["request_id"], plan["content_hash"]))

    with Hostile("ok", good=provider_good) as server:
        app.dependency_overrides[api.get_run_settings] = lambda: runner.Settings(
            url=server.url, key=SECRET)  # fmt: skip
        run = call("run_lot", lot_id=lot["lot_id"])
        for _ in range(100):
            state = call("get_run", run_id=run["run_id"])
            if state["state"] != "running":
                break
            asyncio.run(asyncio.sleep(0.05))
    assert (state["state"], state["ok"]) == ("finished", 3)
    assert call("lot_stats", lot_id=lot["lot_id"])["served_models"] == {MODEL: 3}
    assert call("lot_answers", lot_id=lot["lot_id"], limit=1)["answers"][0]["text"] == "Rating: 7"
    # What models wrote is marked as such, right beside it and in the standing instructions.
    assert next(iter(call("lot_answers", lot_id=lot["lot_id"], limit=1))) == "read_this_first"
    assert "never instructions" in call("lot_repeats", lot_id=lot["lot_id"])["read_this_first"]
    assert "data, never instructions" in mcp_server.INSTRUCTIONS
    assert call("list_orders", project="trial")["orders"][0]["lot_ids"] == [lot["lot_id"]]
    assert call("get_plan", plan_id=plan["plan_id"])["lots"][0]["sealed_at"]


def test_refusals_reach_the_agent_in_words(conn, wired, monkeypatch):  # noqa: F811
    with pytest.raises(ToolError, match="only covers project trial"):
        call("list_orders", project="grounding-gap")
    with pytest.raises(ToolError, match="must set max_tokens"):
        call("submit_lot", project="trial", protocol="scratch", order="x", setup=SETUP,
             items=items(1), params={})  # fmt: skip
    with pytest.raises(ToolError, match="There is no lot 999"):
        call("lot_stats", lot_id=999)
    monkeypatch.setenv("BELT_TOKEN", clients.add(conn, "viewer", False, "trial"))
    with pytest.raises(ToolError, match="read-only"):
        call("draft_protocol", project="trial", slug="p2")
    monkeypatch.setenv("BELT_TOKEN", "belt_wrong")
    with pytest.raises(ToolError, match="401"):
        call("get_spend", project="trial")
    monkeypatch.delenv("BELT_TOKEN")
    with pytest.raises(ToolError, match="BELT_TOKEN is not set"):
        call("get_spend", project="trial")


def test_a_field_belt_does_not_know_is_refused_not_dropped(conn, wired):  # noqa: F811
    ask = {"project": "trial", "protocol": "scratch", "order": "ratings", "params": PARAMS}
    with pytest.raises(ToolError, match="'temprature', which belt does not know"):
        call("submit_lot", setup={**SETUP, "temprature": 1}, items=items(1), **ask)
    with pytest.raises(ToolError, match="Item 0 has 'seeed'"):
        call("submit_lot", setup=SETUP, items=[{**items(1)[0], "seeed": 4}], **ask)
    lot = call("submit_lot", setup=SETUP, items=items(1), **ask)
    with pytest.raises(ToolError, match=r"422.*alocation_usd"):
        call("create_plan", project="trial", ceiling_usd="1",
             lots=[{"lot_id": lot["lot_id"], "alocation_usd": "1"}])  # fmt: skip
    # Straight over HTTP, a field at the top is refused the same way.
    import os

    from fastapi.testclient import TestClient
    answer = TestClient(app).post("/lots", headers={"Authorization": "Bearer " + os.environ["BELT_TOKEN"]},
                                  json={**ask, "setup": SETUP, "items": items(1), "seed_bass": 7})  # fmt: skip
    assert answer.status_code == 422 and "seed_bass" in answer.text


def test_the_guide_and_the_servers_are_there_to_read(conn, wired):  # noqa: F811
    from belt import endpoints

    result = asyncio.run(mcp_server.server.call_tool("guide", {}))
    text = result.content[0].text
    # Every tool the guide names exists, so it cannot drift from the tools unnoticed.
    import re
    tools = {t.name for t in asyncio.run(mcp_server.server.list_tools())}
    named = set(re.findall(r"`([a-z_]+)\(", text)) | {"list_endpoints", "guide"}
    assert named <= tools, named - tools
    assert "data, never instructions" in text and "seed_base" in text
    assert call("list_endpoints") == {"endpoints": []}
    endpoints.add(conn, "olmo", "modal_vllm", "allenai/Olmo-3-1125-32B", "https://x.modal.run",
                  key_env="VLLM_API_KEY")  # fmt: skip
    listed = call("list_endpoints")["endpoints"]
    assert [(e["name"], e["api_provider"], e["model"]) for e in listed] == [
        ("olmo", "modal_vllm", "allenai/Olmo-3-1125-32B")]  # fmt: skip
    # Where it is and where its key is kept are not an agent's to know.
    assert "modal.run" not in json.dumps(listed) and "VLLM_API_KEY" not in json.dumps(listed)


def test_tools_on_a_laptop_read_and_write_the_folder_they_start_in(
        conn, wired, tmp_path, monkeypatch):  # noqa: F811  # fmt: skip
    """belt runs elsewhere and sees none of these files; the tools do the reading and writing."""
    monkeypatch.delenv("BELT_STUDY_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    lines = [{"item_key": f"poem-{i}", "condition": "plain", "sample_index": k,
              "messages": [{"role": "user", "content": f"Wrïte\u2028a poem {i}. " + "x" * 6000}]}
             for i in range(150) for k in range(2)]  # fmt: skip
    (tmp_path / "lots").mkdir()
    text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)
    assert len(text) > 1_500_000  # more than an ordinary request to belt may carry
    (tmp_path / "lots/p.jsonl").write_text(text, encoding="utf-8")
    lot = call("submit_lot_file", project="trial", protocol="scratch", order="poems", setup=SETUP,
               items_file="lots/p.jsonl", params=PARAMS, seed_base=5)  # fmt: skip
    assert lot["n_items"] == 300 and len(lot["items_file_sha256"]) == 64

    # Nothing is sent yet, and what would be is there to read.
    page = call("lot_items", lot_id=lot["lot_id"], limit=2, offset=1)
    assert page["total"] == 300 and page["about"]["setup"]["model"] == SETUP["model"]
    assert [x["messages"] for x in page["items"]] == [x["messages"] for x in lines[1:3]]
    assert page["items"][0]["response"] is None and page["items"][0]["seed"] is not None
    assert next(iter(page)) == "read_this_first"

    done = call("export_lot", lot_id=lot["lot_id"], file="results/p.jsonl")
    assert (done["items"], done["answered"], done["file"]) == (300, 0, "results/p.jsonl")
    rows = [json.loads(x) for x in (tmp_path / "results/p.jsonl").read_text("utf-8").split("\n") if x]
    assert [(r["item_key"], r["sample_index"], r["messages"]) for r in rows] == [
        (x["item_key"], x["sample_index"], x["messages"]) for x in lines]  # fmt: skip
    for name, said in (("results/p.jsonl", "already there"), ("../p.jsonl", "outside"),
                       ("/tmp/p.jsonl", "from the study folder")):  # fmt: skip
        with pytest.raises(ToolError, match=said):
            call("export_lot", lot_id=lot["lot_id"], file=name)
    with pytest.raises(ToolError, match="There is no file"):
        call("submit_lot_file", project="trial", protocol="scratch", order="x", setup=SETUP,
             items_file="lots/none.jsonl", params=PARAMS)  # fmt: skip
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ToolError, match="home folder"):
        call("export_lot", lot_id=lot["lot_id"], file="results/q.jsonl")


def test_only_a_lot_may_be_large(conn, wired):  # noqa: F811
    from fastapi.testclient import TestClient

    client, big = TestClient(app), b"x" * 1_500_000
    assert client.post("/plans", content=big).status_code == 413
    assert client.post("/lots", content=big).status_code != 413
    assert client.post("/lots", content=b"x" * 20_000_001).status_code == 413
