"""Before a plan is put in front of a person: is each lot's route actually served?

belt asks OpenRouter's public listing who serves a model. A lot pinned to a provider
that no longer serves its model can never be answered, and approving it only produces
failures. That is refused before the card is posted, with what is served instead.

What the listing cannot settle is passed on as a warning on the card, not a refusal:
a provider listed as unavailable at the moment, or no endpoint marked for the cheaper
tier. If the listing cannot be read at all, the card says the routes were not checked.
"""

from __future__ import annotations

from datetime import UTC, datetime

import psycopg

from belt.outside import OutsideError, fetch_json

LISTING = "https://openrouter.ai/api/v1/models/{model}/endpoints"
DEADLINE_S = 10.0


def _squash(text) -> str:
    return "".join(c for c in str(text).lower() if c.isalnum())


def _serves(endpoint: dict, pin: str) -> bool:
    """An endpoint's tag is `provider` or `provider/variant`; its name is for people."""
    tag = str(endpoint.get("tag") or "").split("/")[0]
    return _squash(tag) == _squash(pin) or _squash(endpoint.get("provider_name")) == _squash(pin)


def _endpoints(model: str, url: str, transport, cache: dict):
    """The model's endpoints, None if the model is not listed, or an OutsideError."""
    if model not in cache:
        try:
            answer = fetch_json("GET", url.format(model=model), deadline_s=DEADLINE_S,
                                transport=transport, max_bytes=5_000_000)  # fmt: skip
            data = answer.get("data")
            found = data.get("endpoints") if isinstance(data, dict) else None
            cache[model] = [e for e in found if isinstance(e, dict)] if isinstance(found, list) \
                else OutsideError("the listing has no endpoints in it")  # fmt: skip
        except OutsideError as error:
            cache[model] = None if error.status == 404 else error
    return cache[model]


def _stated(endpoints: list[dict]) -> tuple[list[str], bool]:
    """The precisions these endpoints say they serve at, and whether any does not say.
    The listing calls it quantization, and often leaves it as "unknown"."""
    said = {str(e.get("quantization")).lower() for e in endpoints}
    silent = bool(said & {"unknown", "none", ""})
    return sorted(said - {"unknown", "none", ""}), silent


def _for_mode(serving: list[dict], mode: str) -> list[dict]:
    """The endpoints a lot sent this way would land on, as far as tags say."""
    flex = [e for e in serving if str(e.get("tag") or "").endswith("flex")]
    if mode == "flex":
        return flex or serving
    return [e for e in serving if e not in flex] or serving


def seen(model: str, pin: str | None, mode: str, *, url: str = LISTING, transport=None,
         cache: dict | None = None) -> dict | None:  # fmt: skip
    """What the listing says right now about one route, for the record: the precision
    its pinned provider serves at. None if the listing could not be read or the route
    is not listed."""
    found = _endpoints(model + ":batch" if mode == "batch" else model, url, transport,
                       {} if cache is None else cache)  # fmt: skip
    if not isinstance(found, list):
        return None
    serving = _for_mode([e for e in found if _serves(e, pin)] if pin else found, mode)
    if not serving:
        return None
    precisions, silent = _stated(serving)
    return {"precision": precisions, "some_not_stated": silent,
            "endpoints": sorted(str(e.get("tag")) for e in serving)[:20],
            "at": datetime.now(UTC).isoformat(timespec="seconds")}  # fmt: skip


def check_plan(conn: psycopg.Connection, plan_id: int, *, url: str = LISTING,
               transport=None) -> dict:  # fmt: skip
    """{"checked": lots checked, "unchecked": why not (or None), "blocking": [...],
    "warnings": [...], "seen": {lot id: what the listing said about its route}}.
    Blocking entries are written for the agent that made the plan."""
    lots = conn.execute(
        "SELECT o.slug, s.api_provider, s.route_model_id, s.inference_provider, pl.mode, "
        "pl.lot_id, s.precision "
        'FROM plan_lot pl JOIN lot l ON l.id = pl.lot_id JOIN "order" o ON o.id = l.order_id '
        "JOIN setup s ON s.id = o.setup_id WHERE pl.plan_id = %s ORDER BY o.slug",
        (plan_id,),
    ).fetchall()
    cache: dict = {}
    blocking, warnings, said, unchecked, checked, routes_seen = [], [], set(), None, 0, {}
    for slug, api_provider, model, pin, mode, lot_id, declared in lots:
        if api_provider != "openrouter":
            continue
        listed = model + ":batch" if mode == "batch" else model
        found = _endpoints(listed, url, transport, cache)
        if isinstance(found, OutsideError):
            unchecked = f"OpenRouter's listing {found}"[:160]
            continue
        checked += 1
        route = seen(model, pin, mode, url=url, transport=transport, cache=cache)
        if route:
            routes_seen[lot_id] = route
        key = (listed, pin, mode, declared)
        if key in said:  # say each problem once, however many lots share the route
            continue
        said.add(key)
        if found is None:
            blocking.append(
                f"OpenRouter lists no {'batch ' if mode == 'batch' else ''}route for {model} "
                f"(lot {slug})." + (" A batch needs the model to have a ':batch' listing."
                                    if mode == "batch" else ""))  # fmt: skip
            continue
        if not pin:
            continue
        serving = [e for e in found if _serves(e, pin)]
        if not serving:
            others = sorted({str(e.get("tag") or e.get("provider_name")).split("/")[0]
                             for e in found})  # fmt: skip
            blocking.append(
                f"{model} is not served by {pin} on OpenRouter"
                f"{' as a batch' if mode == 'batch' else ''} (lot {slug}); it is served by: "
                f"{', '.join(others) or 'nobody'}. A different provider is a different setup, "
                "so submit the lot again under an order pinned to one of those.")  # fmt: skip
            continue
        if all(isinstance(e.get("status"), int) and e["status"] < 0 for e in serving):
            warnings.append(f"{pin} is listed as unavailable for {model} right now")
        if mode == "flex" and not any(str(e.get("tag") or "").endswith("flex") for e in serving):
            warnings.append(f"no flex endpoint is listed for {model} at {pin}; "
                            "requests may be served at full price")  # fmt: skip
        precisions = route["precision"] if route else []
        if declared and precisions and str(declared).lower() not in precisions:
            blocking.append(
                f"Lot {slug}'s setup says {model} at precision {declared}, and OpenRouter "
                f"lists {pin} serving it at {', '.join(precisions)}. A different precision "
                "is a different model: submit the lot under a setup that says what is served.")  # fmt: skip
        elif not declared and len(precisions) > 1:
            warnings.append(f"{pin} serves {model} at more than one precision "
                            f"({', '.join(precisions)}) and the setup does not say which")  # fmt: skip
    return {"checked": checked, "unchecked": unchecked, "blocking": blocking,
            "warnings": warnings, "seen": routes_seen}  # fmt: skip
