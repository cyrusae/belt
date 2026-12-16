"""Decision models (System One, TypeSafe Jev): DecisionRequest, /api/alpha/decisions, logging.

Everything is offline. Response and listing shapes are the real ones recorded 2026-12-01
(tests/fixtures/or_decisions_*_real.json, or_endpoints_jev_real.json, or_models_all_jev_real.json).
"""

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from harness import Batch, DecisionRequest, RefusedToRun, Request, preflight, run_batch
from harness.cache import request_hash
from harness.cli import app
from harness.estimate import estimate_batch
from harness.parse import decision_expected
from harness.runner import CALL_FIELDS
from harness.spend import total_spend
from tests.conftest import make_batch

FIX = Path(__file__).parent / "fixtures"
JEV = "typesafe/jev-1.14"
runner = CliRunner()


def fx(name):
    return json.loads((FIX / name).read_text())


NOUL = fx("or_decisions_noul_real.json")
CHOICE21 = fx("or_decisions_choice21_real.json")
ERRORS = fx("or_decisions_errors_real.json")
ALL_MODELS = fx("or_models_all_jev_real.json")
CHAT_ONLY = {  # chat model's endpoint listing: architecture says it generates text
    "data": {"id": "test/model", "architecture": {"output_modalities": ["text"]},
             "endpoints": [{"provider_name": "TypeSafe", "tag": "typesafe"}]},
}  # fmt: skip

NOUL_Q = {"grammatical": {"type": "noul", "instructions": "Is it grammatical?",
                          "criteria": {"true": "yes", "false": "no"}}}  # fmt: skip
SCALE = {str(i): f"{i} on a -10 to 10 scale" for i in range(-10, 11)}
CHOICE_Q = {"rating": {"type": "choice", "instructions": "Rate it.", "criteria": SCALE}}


class FakeDecisionAPI:
    """Fake OpenRouter: listings for Jev plus POST /api/alpha/decisions."""

    def __init__(self, behavior=None):
        self.behavior = behavior or (lambda n, body: dict(NOUL))
        self.posts: list[dict] = []
        self.post_paths: list[str] = []
        self.listing_queries: list[str] = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request):
        path = request.url.path
        if request.method == "GET":
            if path.endswith("/models"):
                self.listing_queries.append(request.url.query.decode())
                if request.url.params.get("output_modalities") == "all":
                    return httpx.Response(200, json=ALL_MODELS)
                return httpx.Response(200, json={"data": []})  # the default listing hides Jev
            if path == "/api/v1/models/typesafe/jev-1.14/endpoints":
                return httpx.Response(200, json=fx("or_endpoints_jev_real.json"))
            if path.endswith("/endpoints"):
                return httpx.Response(200, json=CHAT_ONLY)
            return httpx.Response(404, json={})
        body = json.loads(request.content)
        self.posts.append(body)
        self.post_paths.append(path)
        result = self.behavior(len(self.posts), body)
        return result if isinstance(result, httpx.Response) else httpx.Response(200, json=result)


def dec_batch(n=2, name="dec", runs=None, **kwargs) -> Batch:
    kwargs.setdefault("provider_pin", ["typesafe"])
    reqs = [
        DecisionRequest(item_id=f"s{i}", condition="c", run=(runs or [0] * n)[i], seed=i,
                        state={"sentence": f"sentence {i}"}, questions=NOUL_Q)
        for i in range(n)
    ]  # fmt: skip
    return Batch(name=name, model=JEV, requests=reqs, **kwargs)


def rows_of(result):
    return [json.loads(x) for x in (result.run_dir / "calls.jsonl").read_text().splitlines()]


# ---- the request kind -------------------------------------------------------------------------


def test_decision_request_forbids_unknown_fields_and_empty_questions():
    with pytest.raises(ValidationError):
        DecisionRequest(item_id="a", state="x", questions=NOUL_Q, temprature=0)
    with pytest.raises(ValidationError):
        DecisionRequest(item_id="a", state="x", questions={})
    with pytest.raises(ValidationError):
        DecisionRequest(item_id="a", state="x", questions=NOUL_Q, messages=[])
    for state in ("text", {"a": 1}, ["x", "y"]):
        assert DecisionRequest(item_id="a", state=state, questions=NOUL_Q).state == state


def test_a_batch_is_all_chat_or_all_decision():
    chat = Request(item_id="c", messages=[{"role": "user", "content": "hi"}])
    dec = DecisionRequest(item_id="d", state="x", questions=NOUL_Q)
    with pytest.raises(ValidationError, match="all chat requests or all decision"):
        Batch(name="mix", model=JEV, provider_pin=["typesafe"], requests=[chat, dec])
    assert dec_batch().is_decision and not make_batch().is_decision


def test_batchfile_round_trip(tmp_path):
    batch = dec_batch(3)
    batch.to_file(tmp_path / "b.jsonl")
    again = Batch.from_file(tmp_path / "b.jsonl")
    assert again.is_decision and again.requests == batch.requests


def test_cache_key_covers_state_questions_run_and_chat_keys_are_unchanged():
    b = dec_batch(1)
    r = b.requests[0]
    base = request_hash(b, r)
    assert base != request_hash(b, r.model_copy(update={"state": {"sentence": "other"}}))
    assert base != request_hash(b, r.model_copy(update={"questions": CHOICE_Q}))
    assert base != request_hash(b, r.model_copy(update={"run": 1}))
    assert base == request_hash(b, r.model_copy(update={"item_id": "other", "condition": "z"}))
    # a chat key is still the sha256 of the old payload (nobody re-pays for old requests)
    import hashlib

    chat_b = make_batch(1)
    q = chat_b.requests[0]
    old = {"model": chat_b.model, "provider": chat_b.provider, "provider_pin": ["deepinfra"],
           "messages": q.messages, "params": q.params, "seed": q.seed, "run": q.run,
           "reasoning": None}  # fmt: skip
    canonical = json.dumps(old, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert request_hash(chat_b, q) == hashlib.sha256(canonical.encode()).hexdigest()


# ---- running ----------------------------------------------------------------------------------


def test_run_logs_answers_cost_and_pins_the_provider(settings):
    api = FakeDecisionAPI()
    result = run_batch(dec_batch(2), settings=settings, transport=api.transport)
    assert result.counts["errors"] == 0 and result.status == "completed"
    assert set(api.post_paths) == {"/api/alpha/decisions"}
    body = api.posts[0]
    assert body["model"] == JEV and body["state"] == {"sentence": "sentence 0"}
    assert body["provider"] == {"only": ["typesafe"], "allow_fallbacks": False}
    assert "seed" not in body and "messages" not in body
    rows = rows_of(result)
    assert len(rows) == 2 and set(CALL_FIELDS) <= set(rows[0])
    row = rows[0]
    assert row["status"] == "ok" and row["response_text"] is None
    assert row["decision_answers"] == NOUL["answers"]
    assert row["served_model"] == "typesafe/jev-1.14-20261014" and row["served_by"] == "TypeSafe"
    assert row["cost_usd"] == pytest.approx(1.3272e-05) and row["cost_source"] == "reported"
    assert (row["prompt_tokens"], row["completion_tokens"]) == (316, 22)
    assert row["params"] is None and row["finish_reason"] is None
    ledger = [json.loads(x) for x in settings.spend_path.read_text().splitlines()]
    assert {x["provider"] for x in ledger} == {"openrouter"}
    assert total_spend(settings.spend_path) == pytest.approx(2 * 1.3272e-05)


def test_default_listing_is_not_enough_so_all_modalities_is_queried(settings):
    api = FakeDecisionAPI()
    run_batch(dec_batch(1), settings=settings, transport=api.transport)
    assert any("output_modalities=all" in q for q in api.listing_queries)
    assert not any(q == "" for q in api.listing_queries)  # the hiding default is never relied on


def test_second_run_is_all_cache_hits_and_new_run_index_is_a_fresh_call(settings):
    api = FakeDecisionAPI()
    first = run_batch(dec_batch(2), settings=settings, transport=api.transport)
    again = run_batch(dec_batch(2), settings=settings, transport=api.transport)
    assert len(api.posts) == 2 and again.counts["cached"] == 2 and again.total_cost_usd == 0
    cached = rows_of(again)[0]
    assert cached["status"] == "cached" and cached["cost_usd"] == 0.0
    assert cached["decision_answers"] == rows_of(first)[0]["decision_answers"]
    assert cached["served_model"] == "typesafe/jev-1.14-20261014"
    fresh = run_batch(dec_batch(2, runs=[1, 1]), settings=settings, transport=api.transport)
    assert len(api.posts) == 4 and fresh.counts["cached"] == 0


def test_cost_is_estimated_from_input_tokens_when_not_reported(settings):
    body = {k: v for k, v in CHOICE21.items() if k != "usage"}
    body["usage"] = {"input_tokens": 1143, "output_tokens": 180}
    api = FakeDecisionAPI(lambda n, b: body)
    result = run_batch(dec_batch(1), settings=settings, transport=api.transport)
    row = rows_of(result)[0]
    assert row["cost_source"] == "estimated"
    assert row["cost_usd"] == pytest.approx(1143 * 0.000000042)  # completion price is $0


def test_503_is_retried_and_400_is_not(settings):
    flaky = FakeDecisionAPI(
        lambda n, b: httpx.Response(503, json={"error": {"message": "busy", "code": 503}})
        if n == 1 else dict(NOUL)
    )
    result = run_batch(dec_batch(1), settings=settings, transport=flaky.transport)
    assert result.counts["errors"] == 0 and rows_of(result)[0]["attempts"] == 2

    bad = FakeDecisionAPI(lambda n, b: httpx.Response(400, json=ERRORS["bad_question_type_400"]))
    result = run_batch(dec_batch(1, name="bad", runs=[7]), settings=settings, transport=bad.transport)
    row = rows_of(result)[0]
    assert row["status"] == "error" and row["attempts"] == 1 and len(bad.posts) == 1
    assert "Invalid discriminator" in row["error"]
    assert row["decision_answers"] is None and result.status == "failed"


def test_a_200_without_answers_is_malformed_and_retried(settings):
    api = FakeDecisionAPI(lambda n, b: {"model": "x", "usage": {}} if n == 1 else dict(NOUL))
    result = run_batch(dec_batch(1), settings=settings, transport=api.transport)
    assert result.counts["errors"] == 0 and len(api.posts) == 2


def test_choice21_answer_is_stored_whole(settings):
    api = FakeDecisionAPI(lambda n, b: dict(CHOICE21))
    batch = Batch(name="c21", model=JEV, provider_pin=["typesafe"], requests=[
        DecisionRequest(item_id="g", state={"sentence": "x"}, questions=CHOICE_Q)])  # fmt: skip
    row = rows_of(run_batch(batch, settings=settings, transport=api.transport))[0]
    probs = row["decision_answers"]["grammaticality"]["probabilities"]
    assert len(probs) == 21 and probs["-1"] == 0.3


# ---- refusals ---------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["flex", "batch"])
def test_flex_and_batch_are_refused_with_a_clear_message(settings, mode):
    api = FakeDecisionAPI()
    with pytest.raises(RefusedToRun, match="sync mode only"):
        run_batch(dec_batch(1, mode=mode), settings=settings, transport=api.transport)
    assert api.posts == []


def test_provider_without_decisions_endpoint_is_refused(settings):
    with pytest.raises(RefusedToRun, match="no decisions endpoint"):
        run_batch(dec_batch(1, provider="hf"), settings=settings, transport=FakeDecisionAPI().transport)


def test_unpinned_decision_batch_is_refused(settings):
    with pytest.raises(RefusedToRun, match="provider_pin"):
        run_batch(dec_batch(1, provider_pin=None), settings=settings,
                  transport=FakeDecisionAPI().transport)  # fmt: skip


def test_wrong_pin_is_refused_before_any_call(settings):
    api = FakeDecisionAPI()
    with pytest.raises(RefusedToRun, match="deepinfra"):
        run_batch(dec_batch(1, provider_pin=["deepinfra"]), settings=settings, transport=api.transport)
    assert api.posts == []


def test_chat_batch_to_a_decision_model_is_refused(settings):
    api = FakeDecisionAPI()
    chat = make_batch(1, provider_pin=["typesafe"]).model_copy(update={"model": JEV})
    with pytest.raises(RefusedToRun, match="decision-only"):
        preflight(chat, settings, api.transport)


def test_decision_batch_to_a_chat_model_is_refused(settings):
    api = FakeDecisionAPI()
    with pytest.raises(RefusedToRun, match="not a decision model"):
        preflight(dec_batch(1).model_copy(update={"model": "test/model"}), settings, api.transport)
    assert api.posts == []


def test_preflight_reports_decision_only(settings):
    report = preflight(dec_batch(1), settings, FakeDecisionAPI().transport)
    assert report.ok and report.support.decision_only
    assert report.support.output_modalities == ["decisions"]
    assert report.support.sync == {"typesafe"}


def test_estimate_prices_from_all_modalities_listing(settings):
    est = estimate_batch(dec_batch(2), settings=settings, transport=FakeDecisionAPI().transport)
    assert est.priced and est.worst_output_tokens == 0 and est.worst_usd > 0
    assert est.worst_usd == pytest.approx(est.input_tokens * 0.000000042)


def test_cli_check_says_decision_only(settings, monkeypatch, tmp_path):
    import importlib

    pf = importlib.import_module("harness.preflight")
    api = FakeDecisionAPI()
    real_get = pf._get
    monkeypatch.setattr(pf, "_get", lambda provider, path, transport=None, allow_404=False:
                        real_get(provider, path, api.transport, allow_404))  # fmt: skip
    path = tmp_path / "d.jsonl"
    dec_batch(1).to_file(path)
    result = runner.invoke(app, ["check", str(path), "--config", str(settings.root / "harness.toml")])
    assert result.exit_code == 0, result.output
    assert "Decision-only" in result.output and "typesafe" in result.output


# ---- parse.decision_expected ------------------------------------------------------------------


def test_decision_expected_noul_and_score():
    assert decision_expected(NOUL["answers"]["grammatical"]) == 0.04
    score = {"type": "score", "score": 1.99, "probabilities": {"0": 0, "1": 0.01, "2": 0.99}}
    assert decision_expected(score) == 1.99
    no_score = {"type": "score", "probabilities": {"0": 0.5, "1": 0.25, "2": 0.25}}
    assert decision_expected(no_score) == pytest.approx(0.75)


def test_decision_expected_choice_probabilities_and_numeric_mean():
    ans = CHOICE21["answers"]["grammaticality"]
    probs = decision_expected(ans)
    assert sum(probs.values()) == pytest.approx(1.0) and set(probs) == set(SCALE)
    ev = decision_expected(ans, numeric=True)
    manual = sum(float(k) * p for k, p in ans["probabilities"].items()) / sum(ans["probabilities"].values())
    assert ev == pytest.approx(manual) and -3 < ev < 0  # "The cats is sleeping": mildly bad
    with pytest.raises(ValueError, match="numeric"):
        decision_expected({"type": "choice", "choice": "a", "probabilities": {"a": 1}}, numeric=True)


def test_decision_expected_refusal_and_junk_are_none():
    assert decision_expected({"type": "refusal"}) is None
    assert decision_expected(None) is None
    assert decision_expected({"type": "choice", "probabilities": {"a": 0, "b": 0}}) is None
