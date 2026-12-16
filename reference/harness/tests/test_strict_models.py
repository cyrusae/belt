import json

import pytest
from pydantic import ValidationError

from harness.models import Batch, Request
from harness.records import outcome_status


def test_request_rejects_unknown_field():
    with pytest.raises(ValidationError):
        Request(item_id="a", messages=[], temprature=0)


def test_batch_rejects_unknown_field():
    with pytest.raises(ValidationError):
        Batch(name="b", model="m", requests=[], concurency=2)


def test_batchfile_rejects_unknown_fields(tmp_path):
    p = tmp_path / "b.jsonl"
    p.write_text(json.dumps({"type": "header", "name": "b", "model": "m", "bogus": 1}) + "\n")
    with pytest.raises(ValidationError):
        Batch.from_file(p)
    req = {"item_id": "a", "messages": [], "temprature": 0}
    p.write_text(json.dumps({"type": "header", "name": "b", "model": "m"}) + "\n" + json.dumps(req) + "\n")
    with pytest.raises(ValidationError):
        Batch.from_file(p)


def test_circuit_breaker_zero_is_rejected():
    with pytest.raises(ValidationError):
        Batch(name="b", model="m", requests=[], circuit_breaker=0)
    assert Batch(name="b", model="m", requests=[], circuit_breaker=3).circuit_breaker == 3


def test_submitted_batch_is_not_reported_failed():
    assert outcome_status("submitted", {"errors": 0, "done": 0}) == "running"
    assert outcome_status("failed", {}) == "failed"
