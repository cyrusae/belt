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
    seen = report.pop("seen")
    assert report == {"checked": 1, "unchecked": None, "blocking": [], "warnings": []}
    assert next(iter(seen.values()))["precision"] == []  # this listing does not state it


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


# ---- precision ------------------------------------------------------------------------------

DEEP = [{"provider_name": "DeepInfra", "tag": "deepinfra/fp8", "quantization": "fp8"},
        {"provider_name": "DeepInfra", "tag": "deepinfra/fp8/flex", "quantization": "fp8"},
        {"provider_name": "Other", "tag": "other", "quantization": "unknown"}]  # fmt: skip


def precise(conn, precision=None, pin="deepinfra", mode="sync"):  # noqa: F811
    setup = {"api_provider": "openrouter", "model": MODEL, "inference_provider": pin,
             **({"precision": precision} if precision else {})}  # fmt: skip
    lot_id = lot_of(conn, 1, order=f"p-{precision}-{pin}-{mode}".lower(), setup=setup)
    plan_id = approvals.create_plan(
        conn, "trial", [{"lot_id": lot_id, "allocation_usd": 1, "mode": mode}], 5, note="x"
    )
    return plan_id, lot_id


def test_the_listed_precision_is_recorded_and_shown(conn, world):  # noqa: F811
    plan_id, lot_id = precise(conn)
    report = check(conn, plan_id, {MODEL: DEEP})
    assert report["seen"][lot_id]["precision"] == ["fp8"] and not report["blocking"]
    assert report["seen"][lot_id]["endpoints"] == ["deepinfra/fp8"]  # not the flex one
    approvals.request_approval(conn, world, plan_id, route_check=lambda c, p: report)
    assert "Precision fp8" in flat(world.asks[-1]["sections"][0])
    stored = conn.execute("SELECT route_seen FROM plan_lot WHERE lot_id = %s", (lot_id,)).fetchone()
    assert stored[0]["precision"] == ["fp8"]


def test_a_listing_that_does_not_state_precision_says_so(conn, world):  # noqa: F811
    plan_id, lot_id = precise(conn, pin="other")
    report = check(conn, plan_id, {MODEL: DEEP})
    assert report["seen"][lot_id] | {"at": 0} == {
        "precision": [], "some_not_stated": True, "endpoints": ["other"], "at": 0}  # fmt: skip
    approvals.request_approval(conn, world, plan_id, route_check=lambda c, p: report)
    assert "Precision not stated by the listing" in flat(world.asks[-1]["sections"][0])


def test_a_declared_precision_must_be_the_one_served(conn, world):  # noqa: F811
    agrees, _ = precise(conn, "fp8")
    assert check(conn, agrees, {MODEL: DEEP})["blocking"] == []
    differs, _ = precise(conn, "fp16")
    blocked = check(conn, differs, {MODEL: DEEP})["blocking"]
    assert "precision fp16" in blocked[0] and "serving it at fp8" in blocked[0]
    # Where the listing is silent there is nothing to contradict the setup.
    silent, _ = precise(conn, "fp16", pin="other")
    assert check(conn, silent, {MODEL: DEEP})["blocking"] == []


def test_two_precisions_at_one_provider_with_none_declared_is_a_warning(conn, world):  # noqa: F811
    two = [*DEEP[:1], {"provider_name": "DeepInfra", "tag": "deepinfra/fp4", "quantization": "fp4"}]
    plan_id, _ = precise(conn)
    warned = check(conn, plan_id, {MODEL: two})
    assert not warned["blocking"] and "more than one precision (fp4, fp8)" in warned["warnings"][0]


def test_the_agents_reason_is_on_the_card_whatever_the_listing_says(conn, world):  # noqa: F811
    """It was once lost whenever the card also spoke of precision, stated or not."""
    for pin in ("deepinfra", "other"):
        plan_id, _ = precise(conn, pin=pin)
        report = check(conn, plan_id, {MODEL: DEEP})
        approvals.request_approval(conn, world, plan_id, route_check=lambda c, p, r=report: r)
        assert "Precision" in flat(world.asks[-1]["sections"][0])
        assert {"provenance": "fresh", "text": "x"} in world.asks[-1]["why"]
