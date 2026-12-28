"""Is a lot's route served? Checked against a stand-in for OpenRouter's listing."""

import json

import pytest

from belt import approvals, routes
from tests.hostile import MODEL, Hostile
from tests.test_approvals import flat
from tests.test_import_harness import conn  # noqa: F401
from tests.test_runner import PARAMS, items, lot_of, world  # noqa: F401

LUNA = [{"provider_name": "OpenAI", "tag": "openai/flex", "status": 0},
        {"provider_name": "OpenAI", "tag": "openai", "status": -2},
        {"provider_name": "Azure", "tag": "azure", "status": 0}]  # fmt: skip


def listing(by_model: dict) -> Hostile:
    """`by_model`: model id -> endpoints, or a scenario name to answer badly."""

    def pick(path, n):
        entry = by_model.get(path.split("/models/")[1].removesuffix("/endpoints"), "error_404")
        return entry if isinstance(entry, str) else "ok"

    def good(path):
        entry = by_model.get(path.split("/models/")[1].removesuffix("/endpoints"))
        return json.dumps(
            {"data": {"endpoints": entry if isinstance(entry, list) else []}}
        ).encode()

    return Hostile(pick, good=good)


def plan_of(conn, mode="sync", pin="Pinned", model=MODEL):  # noqa: F811
    setup = {"api_provider": "openrouter", "model": model, "inference_provider": pin}
    lot_id = lot_of(conn, 1, order=f"o-{mode}-{pin}".lower(), setup=setup)
    return approvals.create_plan(
        conn, "trial", [{"lot_id": lot_id, "allocation_usd": 1, "mode": mode}], 5, note="x"
    )


def check(conn, plan_id, by_model):  # noqa: F811
    with listing(by_model) as server:
        return routes.check_plan(conn, plan_id, url=server.url + "/models/{model}/endpoints")


def test_a_route_that_is_served_passes(conn, world):  # noqa: F811
    report = check(conn, plan_of(conn), {MODEL: [{"provider_name": "Pinned", "tag": "pinned"}]})
    assert report == {"checked": 1, "unchecked": None, "blocking": [], "warnings": []}


def test_a_provider_that_no_longer_serves_the_model_blocks_with_what_does(conn, world):  # noqa: F811
    report = check(conn, plan_of(conn, pin="openai"), {MODEL: [LUNA[2]]})
    assert len(report["blocking"]) == 1
    assert "not served by openai" in report["blocking"][0] and "azure" in report["blocking"][0]


def test_a_model_with_no_listing_blocks_and_batch_needs_its_own(conn, world):  # noqa: F811
    assert "lists no route" in check(conn, plan_of(conn), {})["blocking"][0]
    batch = plan_of(conn, mode="batch")
    only_sync = {MODEL: [{"provider_name": "Pinned", "tag": "pinned"}]}
    assert "':batch' listing" in check(conn, batch, only_sync)["blocking"][0]
    both = {**only_sync, MODEL + ":batch": [{"provider_name": "Pinned", "tag": "pinned"}]}
    assert check(conn, batch, both)["blocking"] == []


def test_what_the_listing_cannot_settle_is_a_warning(conn, world):  # noqa: F811
    down = check(conn, plan_of(conn, pin="openai"), {MODEL: [LUNA[1]]})
    assert down["blocking"] == [] and "unavailable" in down["warnings"][0]
    flex = plan_of(conn, mode="flex", pin="azure")
    assert "no flex endpoint" in check(conn, flex, {MODEL: LUNA})["warnings"][0]
    assert check(conn, plan_of(conn, mode="flex", pin="openai"), {MODEL: LUNA})["warnings"] == []


@pytest.mark.parametrize("scenario", ["error_500_html", "ok_but_html", "closes_without_a_word",
                                      "ok_but_null", "drip_body"])  # fmt: skip
def test_a_listing_that_cannot_be_read_blocks_nothing(conn, world, scenario, monkeypatch):  # noqa: F811
    monkeypatch.setattr(routes, "DEADLINE_S", 1.0)
    report = check(conn, plan_of(conn), {MODEL: scenario})
    assert report["blocking"] == [] and report["checked"] == 0 and report["unchecked"]


def test_the_card_is_not_posted_for_a_plan_that_cannot_be_served(conn, world):  # noqa: F811
    plan_id = plan_of(conn, pin="openai")
    asks = len(world.asks)

    def checker(by_model):
        return lambda c, p: check(c, p, by_model)

    with pytest.raises(approvals.NotAllowed, match="cannot be served.*served by: azure"):
        approvals.request_approval(conn, world, plan_id, route_check=checker({MODEL: [LUNA[2]]}))
    assert len(world.asks) == asks
    assert (
        conn.execute("SELECT status FROM plan WHERE id = %s", (plan_id,)).fetchone()[0] == "draft"
    )

    # Served but listed as unavailable: asked, with the warning where the person sees it.
    approvals.request_approval(conn, world, plan_id, route_check=checker({MODEL: [LUNA[1]]}))
    head = flat(world.asks[-1]["sections"][0])
    assert "Routes 1 warning(s) openai is listed as unavailable" in head


def test_the_card_says_when_routes_were_checked_or_could_not_be(conn, world):  # noqa: F811
    ok = plan_of(conn)
    served = {MODEL: [{"provider_name": "Pinned", "tag": "pinned"}]}
    approvals.request_approval(conn, world, ok, route_check=lambda c, p: check(c, p, served))
    assert "Routes all served as pinned" in flat(world.asks[-1]["sections"][0])
    other = plan_of(conn, pin="other")
    approvals.request_approval(
        conn, world, other, route_check=lambda c, p: check(c, p, {MODEL: "error_500_html"})
    )
    assert "Routes not checked" in flat(world.asks[-1]["sections"][0])
